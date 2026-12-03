# parkour：跨箱（hhtools parkour 动捕 PKO001 / PKO002）

人类动捕：hhtools parkour mocap（Hugging Face `YaojieShen/hhtools_parkour_mocap`，PARC 风格，共 143 条：PKO001–015 + 空翻）。我们只拷了训练要用的 24 条：`5090D-4:/data/miku/datasets/raw/hhtools_parkour_mocap`（5090D-3 有副本）。
只有低箱 PKO001（0.34 m）和中箱 PKO002（0.49 m）；mid_01–04 单手撑，左手从不碰箱——几乎没有撑越，撑越数据见 `vault.md`。
训练格式目录 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_parkour_<版本>`。本地预览：`datasets/parkour/<版本>/`。

---

## parkour_v3（当前训练用）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_parkour_v3`（FIX_NOTES、`repair.yaml`）。
- 日期：11-29 15:33。
- 生成：`repair_glitch_frames repair parkour_v2 --select-flagged`（367d661）。
- 相对 v2：修 21 段的单帧速度尖峰（踝最大 6.0 m/s）：钉住支撑脚（来自机器人自己的接触，因为找不到逐帧对齐的人体源）+ Hermite 插值；754 / 10378 帧改动。
- 规模：24 段。
- 状态：FIX_NOTES 写"未定稿"，随合并集 v8 定稿（11-30）。
- 用在：v7–v20。
- 本地预览：`datasets/parkour/parkour_v3/`（原 data_fix_start/parkour_fix，修前修后对比 + index.md）。

## parkour_v2

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_parkour_v2`（FIX_NOTES、`start_fix.yaml`）。
- 日期：11-29 13:35。
- 生成：`fix_start_glitch fix parkour_v1`（6e24600）。
- 相对 v1：24 段都切掉开头 6–17 帧（中位 11），去掉重定向 warm-up 的开头跳变（reset 用第 0 帧速度会把机器人踢飞）。
- 状态：中间版本。用在：v5、v6。
- 本地预览：`datasets/parkour/parkour_v2/`（`pko002_mid_10__orig.mp4` / `__fixed.mp4`，原 data_fix_start 顶层）。

## parkour_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_parkour_v1`（无 README）；5090D-3、4090-9 有副本。工作目录 `5090D-4:/data/miku/datasets/acp_rp1_work/parkour`、`boxclips`。
- 日期：11-16 18:26。
- 生成：hhtools meshmimic（interaction mesh）人 → RP1 重定向，腿 / 手臂 IK 修复；MOTION_FOLDER a3e335e。具体命令不明（没有 README）。
- 规模：24 段（PKO001 low + PKO002 mid）。
- 状态：定稿（作为第一个 RP1 训练集使用，没有正式 README）。
- 用在：parkour_v1（单独）、parkour_box50_v1 起所有早期合并集，到 amassstairs_v4。
