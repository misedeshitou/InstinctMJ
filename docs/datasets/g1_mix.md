# g1_mix：G1 训练集（分支 acp_origin_reconstruct_g1 的 MOTION_FOLDER）

从 ACP G1 23 自由度动作包（`Unitree_G1_Parkour_Dataset/g1 datasets`，863 段，50 Hz，TerrainMotion 格式，按 `motions/<类别>/` 分目录）里按类别挑片段、按类别定时长占比。
- 生成：`scripts/acp/merge_datasets.py --categories 目录=占比,...`（f15c6d4）。每类所有片段用同一个权重，使该类 Σ 权重 × 时长 / 总和 = 占比；配合 runner 的 `return_clip_weights`（按时长先验）生效。
- 渲染预览：本机 `Code/Datasets/miku_lib/miku_01_g1/renders/`（全包 863 段）；本版本用到的拷在 `datasets/g1_mix/<版本>/`。

## acp_origin_reconstruct_g1_v1

- 云端目录：`5090D-17:/data/miku/datasets/acp/acp_origin_reconstruct_g1_v1`（`~/Datasets/acp/` 下有同名软链接）。用户要求不拷到 5090D-4。
- 日期：2026-12-07 14:43 首次生成；15:05 源包删掉 `stairs_slip_R_001__A300`（BONES-SEED 上楼失足）后用同样的参数重建（目录里的 `BUILD.log` 有说明）。
- 来源：5090D-17 `/data/miku/Unitree_G1_Parkour_Dataset/g1 datasets`（重建时 metadata.yaml sha256 73fed441…）。这 8 类的文件和 4090-8 那份逐个 sha256 一致。目录里带一份 `robot/`（G1 模型）。
- 内容：8 类，**285 段、275 个地形，约 41 分钟**。梯子（ladder_climbing）还在修，这版不加。

| 类别（目录） | 段数 | 时长 | 用户比例 | 时长占比 | 每段权重 |
|---|---|---|---|---|---|
| stairs | 60 | 626 s | 1 | 9.35 % | 0.370 |
| climbing | 49 | 748 s | 1.5 | 14.02 % | 0.465 |
| steps（ascent 41 + descent 6） | 47 | 383 s | 1 | 9.35 % | 0.605 |
| precision_stepping/stepping_stones | 60 | 263 s | 2 | 18.69 % | 1.766 |
| precision_stepping/gaps | 39 | 182 s | 1.2 | 11.21 % | 1.532 |
| balance_beams | 12 | 132 s | 2 | 18.69 % | 3.520 |
| ground_recovery | 14 | 108 s | 1.5 | 14.02 % | 3.226 |
| walking_running | 4 | 40 s | 0.5 | 4.67 % | 2.938 |

- 用户给的比例里还有 ladder = 2.5；梯子加回来后按 13.2 的总和重新折算（出 v2）。
- 每条 motion 记录有 `dataset` = 类别目录最后一段（runner 按它分组监控）和 `category` = 完整目录。
- 状态：**未定稿**（没打 `.tar.zst`，没放 NAS）。
- 用在：`acp_origin_reconstruct_g1` 分支 `MOTION_FOLDER`（RP1 任务 ID，G1 机器人）；Stage 3 训练场地形按这 8 类的地形参数重新设计（`goal_terrains.ARENA_TYPES`）。
