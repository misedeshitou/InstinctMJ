# One-off dataset build scripts

Rules: AGENTS.md「数据集版本」(2026-12-07). A script here turns **one** parent version into **one** new draft, e.g.
`builds/stepstones/v15/deepen_pits.sh` (parent `parts/rp1/stepstones/v14`, target `parts/rp1/stepstones/v15`).

- Put it in `builds/<terrain or set>/<target version>/`, commit it, then run it on the server (5090D-17).
- First line of work: `python -m instinct_mj.scripts.acp.builds.ds_guard begin --parent <id> --target <id> --script "$0" -- "$@"`,
  last: `... ds_guard end --target <id>`. The guard refuses a target outside `_drafts/`, a target that already ran
  (`_build/DONE`) and a target made from another parent; it writes `_build/BUILD.md` and freezes a copy of the script.
- Write only into the target (`~/Datasets/_drafts/<id>`). Make the draft with `mds new <parent> <id>` when the script
  edits a copy, or let `begin` create it when the script writes from scratch.
- Reusable tools (parametrised, no version baked in) stay in `scripts/acp/` (`label_contacts.py`, `merge_datasets.py`, ...).
- Training sets are not built here: they come from `compose.yaml` (`mds compose`, to do).
