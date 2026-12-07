# getup：躺地起身（BONES-SEED）

## getup_v1（唯一版本）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_getup_v1` + `.tar.zst`（README、`lift_core.json`、`leg_ik_fix.json`）；5090D-3 有副本。工作目录 `/data/miku/work/rp1_stairs_getup_v1`（5090D-17 上的副本 12-07 已删）。
- 日期：11-27 生成，目录 11-28 10:34。
- 生成：BONES-SEED RP1 库 `rp1_soma_uniform_seed_nomirror_50hz` 的 `stand_up_lying*_R_002`（演员 A472–A475）→ `gmr_to_pm.py` → `partymimic_to_acp --flat` → `lift_core`（核心连杆离地 5 mm）→ `leg_ik_fix --limbs legs arms`（GPU）→ `label_contacts`；InstinctMJ d106aec 起。MOTION_FOLDER fdd219d。
- 规模：8 段，3080 帧 / 1.0 min（12 段里用户看视频挑了 8 段）。
- 状态：**定稿**（11-27）。
- 用在：只在 `parkour_box50_stairs_stepstones_getup_v1`（11-28 上午）；之后起身动作由 lafan_v2 的 fallAndGetUp 提供，getup_v1 不再训练。Stage 3 的 getup 地形 12-02 也去掉了（affd3ae）。
- 本地预览：无。
