# g1_mix：G1 训练集（分支 acp_origin_reconstruct_g1 的 MOTION_FOLDER）

从 ACP G1 23 自由度动作包（`Unitree_G1_Parkour_Dataset/g1 datasets`，863 段，50 Hz，TerrainMotion 格式，按 `motions/<类别>/` 分目录）里按类别挑片段、按类别定时长占比。
- 生成：`scripts/acp/merge_datasets.py --categories 目录=占比,...`（f15c6d4）。每类所有片段用同一个权重，使该类 Σ 权重 × 时长 / 总和 = 占比；配合 runner 的 `return_clip_weights`（按时长先验）生效。
- 渲染预览：本机 `Code/Datasets/miku_lib/miku_01_g1/renders/`（全包 863 段）；本版本用到的拷在 `datasets/g1_mix/<版本>/`。

## sets/g1_main/v10（2026-12-14，在用；MOTION_FOLDER 见下面 HISTORY 的提交）

- parent：`sets/g1_main/v9`（69 条）。构建：`scripts/acp/builds/g1_main/v10/pit_depths.py` @ e4596ad，记录在数据集的 `_build/`、`REVIEW.md`（两轮审核）。
- 改动（用户 12-14）：9 条梅花桩片段（dataset `stepping_stones`）各再加 3 份不同坑深的地形，坑底顶面在桩顶下 0.5–0.8 / 0.8–1.2 / 1.2–1.5 m 各一份；每个区间 9 格、每条取不同一格的中心（种子 0），27 个深度互不相同，名字 `<片段>__pit<cm>`。原片段保留（0.48–0.64 m）。v9 的坑比 S3 梅花桩格子的 1.5 m 浅得多。
- 做法：桩顶 / 落脚点不变；动作和接触 sidecar 是 v9 的硬链接（接触全在桩顶 z=0）；mesh 是原 mesh 平移坑底 / 桩底顶点（同一三角剖分），`geoms.yaml` 同步改。
- 权重：梅花桩片段权重 /4，类别时间占比和 v9 相同。共 96 条、96 个地形。
- 检查：27 个新地形与原地形 2 万点高度逐点比，桩顶 0 误差、坑底 = -depth；render_replay 无悬空 / 躯干穿透，脚穿透最大 2.1 cm 与 v9 原片段相同。

## acp_origin_reconstruct_g1_v2

- 云端目录：`5090D-17:/data/miku/datasets/acp/acp_origin_reconstruct_g1_v2`（`~/Datasets/acp/` 下同名）。
- 日期：2026-12-07 15:33。
- 相对 v1：加入 `ladder_climbing`（10 段、92 s，梯子接触标注 12-07 14:26 修好后的版本；`ladder_60__variety_tilt4_115010` 已从源包删除），用户比例 ladder = 2.5。其余 8 类片段和 v1 完全一样，只是占比按 9 类合计 13.2 重新折算。
- 来源：5090D-17 `/data/miku/Unitree_G1_Parkour_Dataset/g1 datasets`（metadata.yaml sha256 73fed441…，和 v1 重建时同一份）。梯子 20 个文件和 4090-8 那份 sha256 一致。
- 规模：**295 段、285 个地形，约 42.5 分钟，52 MB**。

| 类别 | 段数 | 时长 | 用户比例 | 时长占比 | 每段权重 |
|---|---|---|---|---|---|
| stairs | 60 | 626 s | 1 | 7.58 % | 0.311 |
| climbing | 49 | 748 s | 1.5 | 11.36 % | 0.391 |
| steps | 47 | 383 s | 1 | 7.58 % | 0.509 |
| stepping_stones | 60 | 263 s | 2 | 15.15 % | 1.484 |
| gaps | 39 | 182 s | 1.2 | 9.09 % | 1.288 |
| balance_beams | 12 | 132 s | 2 | 15.15 % | 2.959 |
| ground_recovery | 14 | 108 s | 1.5 | 11.36 % | 2.712 |
| walking_running | 4 | 40 s | 0.5 | 3.79 % | 2.470 |
| ladder_climbing | 10 | 92 s | 2.5 | 18.94 % | 5.309 |

- 梯子数据：倾角 46–68°（中位 53.5°），横档间距 0.22–0.27 m（中位 0.25），横档长 1.50 m、半径 2 cm，最低一档 0.22 m，没有扶手（手抓横档），平台和最高一档齐平。2 段 top-out（爬 6–7 档上到 1.26–1.35 m 平台），8 段长梯只往上爬（脚到 2.96–3.77 m，不上平台）。
- 预览：本地 `datasets/g1_mix/acp_origin_reconstruct_g1_v2/`（295 段，梯子是修好接触后重渲的版本）。
- 状态：**未定稿**。用在：`acp_origin_reconstruct_g1` 分支 `MOTION_FOLDER`（替换 v1）。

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
- 状态：**未定稿**（没打 `.tar.zst`，没放 NAS）；当天被 v2 取代，没有训练过。
- 用在：`acp_origin_reconstruct_g1` 分支 `MOTION_FOLDER`（0a5e150，v2 起换掉）（RP1 任务 ID，G1 机器人）；Stage 3 训练场地形按这 8 类的地形参数重新设计（`goal_terrains.ARENA_TYPES`）。
