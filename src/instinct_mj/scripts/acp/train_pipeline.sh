#!/usr/bin/env bash
# ACP Stage 1 -> Stage 2 -> Stage 3 in one process chain on one GPU, each stage from the last checkpoint of the previous one.
#
#   bash src/instinct_mj/scripts/acp/train_pipeline.sh <pipeline dir> [--robot RP1|G1] [--seed S] [--iters "N1 N2 N3"]
#        [--save-interval N] [-- <extra instinct-train args for every stage>]
#
# Run it from the repo root (``logs/`` there is the run root). The experiment of stage k is ``<task experiment>_<pipeline name>``, so the
# newest run dir of that experiment is the run of this pipeline. State in <pipeline dir>/: ``stage<k>.run`` (run dirs of the stage, one per
# start) and ``stage<k>.done`` (the final checkpoint). Running it again continues: a finished stage is skipped, an unfinished one resumes
# from its latest checkpoint (same-stage resume keeps the iteration count). SIGTERM / SIGINT are passed to instinct-train, which saves a
# checkpoint after the current iteration (``ACPRunner.request_stop``); the pipeline then stops without starting the next stage.
set -uo pipefail

[ $# -ge 1 ] || { sed -n 2,13p "$0"; exit 2; }
PDIR=$(realpath -m "$1"); shift
ROBOT=RP1; SEED=1; ITERS=""; SAVE=""; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --robot) ROBOT=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    --iters) ITERS=$2; shift 2 ;;
    --save-interval) SAVE=$2; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
NAME=$(basename "$PDIR")
TASKS=("Instinct-ACP-Track-$ROBOT-v1" "Instinct-ACP-Stage2-$ROBOT-v1" "Instinct-ACP-Stage3-$ROBOT-v1")
R=$(echo "$ROBOT" | tr 'A-Z' 'a-z')
EXPS=("${R}AcpTrackV1_$NAME" "${R}AcpStage2V1_$NAME" "${R}AcpStage3V1_$NAME")
DEF_ITERS=(30000 10000 10000)
if [ -n "$ITERS" ]; then read -r -a IT <<< "$ITERS"; else IT=("${DEF_ITERS[@]}"); fi
[ ${#IT[@]} -eq 3 ] || { echo "--iters needs three numbers" >&2; exit 2; }
[ -d logs ] || { echo "run it from the repo root (no logs/ here: $PWD)" >&2; exit 2; }
mkdir -p "$PDIR"
log() { echo "[pipeline $NAME $(date '+%F %T')] $*" | tee -a "$PDIR/pipeline.log"; }

CHILD=""
STOP=0
on_signal() { STOP=1; log "got $1, passing it to instinct-train (pid ${CHILD:-none})"; [ -n "$CHILD" ] && kill -"$1" "$CHILD" 2>/dev/null; }
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT

latest_ckpt() {  # newest model_<it>.pt (by iteration) of a run dir
  ls "$1"/model_*.pt 2>/dev/null | sed -E 's/.*model_([0-9]+)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2
}

log "start: robot $ROBOT seed $SEED iters ${IT[*]} save_interval ${SAVE:-default} GPU ${CUDA_VISIBLE_DEVICES:-unset} extra: ${EXTRA[*]:-}"
PREV_RUN=""; PREV_CKPT=""
for k in 0 1 2; do
  s=$((k + 1)); N=${IT[$k]}
  [ "$STOP" = 1 ] && { log "stopped before stage $s"; exit 143; }
  if [ -f "$PDIR/stage$s.done" ]; then
    PREV_CKPT=$(cat "$PDIR/stage$s.done"); PREV_RUN=$(dirname "$PREV_CKPT")
    log "stage $s already done: $PREV_CKPT"; continue
  fi
  ARGS=("${TASKS[$k]}" --agent.experiment-name "${EXPS[$k]}" --agent.seed "$SEED" --agent.max-iterations "$N")
  [ -n "$SAVE" ] && ARGS+=(--agent.save-interval "$SAVE")
  RESUME=""  # latest checkpoint of the newest earlier start of this stage that has one
  for r in $(tac "$PDIR/stage$s.run" 2>/dev/null); do RESUME=$(latest_ckpt "$r"); [ -n "$RESUME" ] && break; done
  RESUME_IT=${RESUME##*model_}; RESUME_IT=${RESUME_IT%.pt}
  if [ -n "$RESUME" ] && [ "$RESUME_IT" -ge "$N" ]; then
    # the stage reached its last iteration but .done was never written (stopped / killed after the final save): a resume would run zero
    # iterations, save nothing and stop again, forever
    echo "$RESUME" > "$PDIR/stage$s.done"; log "stage $s already at iteration $N: $RESUME (done)"
    PREV_RUN=$(dirname "$RESUME"); PREV_CKPT=$RESUME; continue
  fi
  if [ -n "$RESUME" ]; then
    log "stage $s: resume from $RESUME"
    ARGS+=(--agent.load-run "$(dirname "$RESUME")" --agent.load-checkpoint "$(basename "$RESUME")")
  elif [ $k -gt 0 ]; then
    log "stage $s: start from $PREV_CKPT"
    ARGS+=(--agent.load-run "$PREV_RUN" --agent.load-checkpoint "$(basename "$PREV_CKPT")")
  else
    log "stage $s: start from scratch"
  fi
  ARGS+=("${EXTRA[@]}")
  EXPDIR=logs/instinct_rl/${EXPS[$k]}
  before=$(ls -d "$EXPDIR"/*/ 2>/dev/null | sort | tail -1)
  log "stage $s: instinct-train ${ARGS[*]}"
  instinct-train "${ARGS[@]}" &
  CHILD=$!
  RUN=""
  while kill -0 "$CHILD" 2>/dev/null; do  # record the run dir as soon as it exists (a pipeline killed later still resumes from it)
    if [ -z "$RUN" ]; then
      cand=$(ls -d "$EXPDIR"/*/ 2>/dev/null | sort | tail -1)
      if [ -n "$cand" ] && [ "$cand" != "$before" ]; then RUN=$(realpath "$cand"); echo "$RUN" >> "$PDIR/stage$s.run"; log "stage $s: run dir $RUN"; fi
    fi
    sleep 15 & wait $! 2>/dev/null  # interruptible by the traps
  done
  wait "$CHILD"; rc=$?
  CHILD=""
  if [ -z "$RUN" ]; then
    cand=$(ls -d "$EXPDIR"/*/ 2>/dev/null | sort | tail -1)
    if [ -n "$cand" ] && [ "$cand" != "$before" ]; then RUN=$(realpath "$cand"); echo "$RUN" >> "$PDIR/stage$s.run"; fi
  fi
  FINAL="$RUN/model_$N.pt"
  if [ -n "$RUN" ] && [ -f "$FINAL" ] && [ "$STOP" = 0 ]; then
    echo "$FINAL" > "$PDIR/stage$s.done"; log "stage $s done (exit $rc): $FINAL"
    PREV_RUN=$RUN; PREV_CKPT=$FINAL
  else
    log "stage $s stopped (exit $rc, stop=$STOP), latest checkpoint: $( [ -n "$RUN" ] && latest_ckpt "$RUN") ; run the pipeline again to resume"
    exit $([ "$STOP" = 1 ] && echo 143 || echo 1)
  fi
done
log "all three stages done: $(cat "$PDIR/stage3.done")"
