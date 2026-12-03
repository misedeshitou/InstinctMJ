# beam：平衡木 / 独木桥

两条路线：
- 旧路线（beam_v1–v4）：AMASS KIT **平地直线行走** → G1 → RP1（R2R）→ `narrow_stance` 把双脚收到 0.10 m 梁的中线。**不是梁上动捕。**
- 新路线（beam_mocap_*）：AMASS KIT **真正在梁上走的动捕**（`513/balance_on_beam*` 11 条 + `{3,167,183,314,317,348,359,423,425}/go_over_beam*` 85 条）→ hhtools 原始重定向。

训练格式目录 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_<名字>`（5090D-3 有副本），每个目录有 README 或 FIX_NOTES。人类源数据 `5090D-3:/data/miku/datasets/amass-smplh-kit/KIT`（SMPL-H，100 fps）。
本地预览：`datasets/beam/<版本>/`。

---

## beam_mocap_v1（当前训练用）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_beam_mocap_v1` + `.tar.zst`（README、`build.yaml`、`build.log`）；5090D-3 有相同副本。没放 NAS（NAS 满）。
- 日期：12-01 00:47（11-30 晚生成）。
- 生成：hhtools（fork misedeshitou/human-humanoid-tools `rp1-fixes` 70db17c）Newton IK，预设沿用梅花桩（防悬空关掉），**不修 IK**（用户决定）；`beam_mocap --width 0.25`（4d832dc、bfdf398、888a6c4）+ `label_contacts`。动作只做刚体变换和 100 → 50 Hz。
- 相对 beam_v3：**换成真实梁上动捕**。梁按 RP1 落脚点重建，0.25 m 宽（脚印横向范围 + 两侧各 2 cm 放得下的才收），梁顶比地面高 4–8 cm，前后是地面，梁两侧 1.5 m 坑。
- 为什么：旧数据不是梁上动作；hhtools 把 RP1 两脚横向分开约 10–12 cm（人是一前一后），放不上 0.10 m 梁，用户决定动作不改、把梁加宽到 0.25 m。
- 规模：41 段，5.0 min（96 条源中 94 条转换成功，41 条放得下 0.25 m）。
- 状态：**定稿**（12-01）。
- 用在：v10–v20。权重每段 3.409460，占比保持 10.6%（v16 起随其他来源变化见 training_mix.md）。
- 本地预览：`datasets/beam/beam_mocap_v1/`（`train_layout_025/` 是 0.25 m 梁上的 GIF；`train_layout/` 是更早 94 段一起放在 0.30 m 梁上那次的 GIF，其中 kit314 06/09 现在在 v1 里，其余属于 wide_v1）。

## beam_mocap_wide_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_beam_mocap_wide_v1` + `.tar.zst`（README）；5090D-3 有副本。
- 日期：12-01 00:47。
- 生成：同 v1，`--width 0.30 --clips <v1 放不下的 53 条>`（888a6c4）。
- 内容：53 段 / 6.7 min，梁 0.30 m（需要 0.25–0.30 m）。
- 状态：**定稿，保留不训练**（用户决定）。
- 用在：无。

## beam_mocap 原始重定向

- 云端：`5090D-3:/data/miku/runs/beam_mocap_rp1/{rp1,src,videos,robots/rp1}`，脚本 `~/acp_rp1_scratch/beam_mocap/`。
- 日期：11-30 晚。
- 本地预览：`datasets/beam/beam_mocap_raw_retarget/`（`videos/KIT/<subj>/` 是 RP1 | 人的并排视频，`render_summary.txt` 每条的帧数、梁高、最大穿模）。

## beam_v4

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_beam_v4`（只有 `widen_beam.yaml`，无 README）。
- 日期：11-30 18:39。
- 生成：`widen_beam --width 0.24`（7d3b52d）：beam_v3 的梁盒子加宽到 0.24 m（约 3 个 RP1 脚宽），动作不变。
- 为什么：0.10 m 梁太难（holdout 评测 beam 成功率 0.12）；同一时间改走真实梁上动捕路线。
- 规模：34 段。
- 状态：**弃用**（没进任何合并集，被 beam_mocap_v1 取代）。
- 本地预览：`datasets/beam/beam_v4/`（34 段视频、`widen_beam.yaml`、`data_checks.yaml`）。

## beam_v3

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_beam_v3`（FIX_NOTES、`repair.yaml`）。
- 日期：11-29 15:33。
- 生成：`repair_glitch_frames repair beam_v2 --select-flagged --no-ease`（367d661）。
- 相对 v2：修 21 段的速度尖峰（踝最大 2.6 m/s），1333 / 10624 帧改动；支撑来自机器人自己的接触。
- 状态：随 v8 定稿（11-30）。
- 用在：v7、v8、v9。
- 本地预览：`datasets/beam/beam_v3/`（原 data_fix_start/beam_fix，修前修后对比 + index.md）。

## beam_v2

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_beam_v2` + `.tar.zst`（README、`beam_onoff.yaml`）；5090D-3 有副本；工作目录 `5090D-3:/data/miku/datasets/acp_rp1_work/beam_onoff`。
- 日期：11-28 20:20。
- 生成：`beam_onoff`（5ff45ca）：在每段 KIT 梁上片段前后接一段 RP1 soma 平地行走（motion matching 选接缝、0.4 s min-jerk 过渡、去滑），每段一个地形：地面 / 梁（坑上）/ 地面，齐平；再 `narrow_stance` + `label_contacts`。
- 相对 v1：加上**上梁、下梁的行走**（v1 从梁上开始、在梁上结束）。
- 为什么：用户要求"训练时是普通地板、周围是深坑，并且要有上梁、下梁的行走"。
- 规模：34 段 / 343 s（2 段太短放不下梁）；梁长 1.3–2.0 m。
- 状态：**定稿**（11-28 用户看渲染确认）。
- 用在：..._ladder_beam_v2、amassstairs_v1–v6。

## beam_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_beam_v1`（README）。
- 日期：11-28 19:32。
- 生成：`beam_to_train`（0b49f00、bb29527）把 acp_beam_rp1_batch_v1 转成训练布局：两端地面与梁顶齐平（z = 0），梁下 1.5 m 坑；动作逐字节不变。
- 规模：36 段。
- 状态：被 v2 取代。用在：..._ladder_beam_v1。

## acp_beam_rp1_batch_v1 / acp_beam_batch_v1（源批次）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_beam_batch_v1`（G1，11-28 15:58）、`acp_beam_rp1_batch_v1`（RP1，11-28 19:13），都有 README + `.tar.zst`；5090D-3 有副本。还有试验目录 `acp_beam_smoke_v0`。
- 生成：`select_straight_walks`（KIT 543 条 walking → 时长 1.5–8 s、横向偏离 ≤ 0.15 m → 每人最多 3 条，40 条）→ `amass_to_beam` 重定向到 G1（ca7c3cf）→ hhtools R2R 到 RP1（38 条，2 条无法定根高）→ `narrow_stance --mode beam` 收窄到 0.10 m 梁（RP1 脚宽 8 cm）。
- 规模：RP1 36 段。状态：用户批准（11-28）。
