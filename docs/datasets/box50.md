# box50：上下约 50 cm 箱子（BONES-SEED）

训练格式目录 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_box50_<版本>`。本地预览：`datasets/box50/<版本>/`。

---

## box50_v2（当前训练用）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_box50_v2`（FIX_NOTES、`repair.yaml`）。
- 日期：11-29 15:33。
- 生成：`repair_glitch_frames repair box50_v1 --select-flagged`（367d661）。
- 相对 v1：修 19 段的速度尖峰（踝最大 2.5 m/s）；支撑来自机器人自己的接触；1191 / 6756 帧改动。
- 规模：76 段。
- 状态：FIX_NOTES 写"未定稿"，随合并集 v8 定稿（11-30）。
- 用在：v7–v20。
- 已知问题：12-02 参考穿模扫描（本地 `datasets/training_mix/amassstairs_v14/pen_scan_v14.txt`，云端 `5090D-4:/data/miku/runs/pen_videos_v14/`）里 come_up 片段膝盖穿箱 5–9.6 cm（come_up_50cm_box_R_001__A056 最深），没处理。
- 本地预览：`datasets/box50/box50_v2/`（原 data_fix_start/box50_fix，修前修后对比 + index.md）。

## box50_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_box50_v1`（README、`report.json`）；5090D-3、4090-9 有副本。输入 `4090-9:/data/miku/work/box_terrain`（82 段 + `stats.json`），拷到 `acp_rp1_work/box_terrain`。
- 日期：11-27 16:10。
- 生成：PartyMimic RP1 库（`partymimic_rp1/rp1_mix`：BONES-SEED G1 重定向 → hhtools R2R 到 RP1；4090-9 `/data/miku/datasets/partymimic_rp1`，NAS 有 `partymimic_rp1.tar.zst`）里的箱子片段，I-supermimic `tools/data/recover_box.py`（分支 `terrain-force`）从动作反推箱子 → `partymimic_to_acp`（InstinctMJ `acp-rp1` 分支，5090D-2 上跑）+ `label_contacts`。MOTION_FOLDER 2c50320。
- 规模：76 段，26207 帧 / 8.7 min。看视频后剔除 6 段（身体深穿箱，用户 11-27）。
- 状态：**定稿**（11-27 用户看视频确认）。
- 用在：parkour_box50_v1 起所有早期合并集，到 amassstairs_v6。
