# g1_parkour：ACP G1 动作数据集（G1 23 DoF 跑酷包）及其派生集

ACP G1 23 DoF 动作包（来源 AME2、PartyMimic、RoboParty、BONES-SEED、Motion Decode，包内 README 说明格式），50 Hz，按类别分目录 `motions/<类别>/`，每条带 `.contacts.npz`（9 个部位的逐帧接触）。
派生集：`parkour_rp1_v1`（RP1 重定向版，扁平 `motions/`）、`acp_origin_reconstruct_g1_v1`（`acp_origin_reconstruct_g1` 分支用的 8 类按时间份额取样子集，`merge_datasets --categories`，f15c6d4）。
本地预览：`Datasets/miku_lib/miku_01_g1/renders/`（`render_g1_dataset.py` 全量渲染，`index.csv`）。

---

## g1_parkour_20261207（当前）

- 云端：`4090-8:/data/miku/datasets/Unitree_G1_Parkour_Dataset/g1 datasets`、`5090D-17:/data/miku/Unitree_G1_Parkour_Dataset/g1 datasets`（两份逐文件一致；5090D-17 的 `~/Datasets/acp/acp_motions_g1_parkour_v1` 是指向它的软链）。渲染：`4090-8:/data/miku/renders/miku_01_g1/`。
- 日期：12-07。
- 相对原包（863 条、815 个地形）：
  - 删掉 `ladder_climbing/ladder_60__variety_tilt4_115010`（用户要求）和 `stairs/stairs_slip_R_001__A300`（BONES-SEED · 上楼失足，用户要求），连同各自独用的地形 64、1074；`metadata.yaml`（条数、帧数、时长）、`metadata/categories.yaml`、`metadata/motions/<类别>.yaml`、README 计数同步改。
  - 补 `ladder_climbing` 剩下 10 条的手部接触：原标注漏得多（例如 `ladder_62__handkeyed_cycle_c7` 左手离横档 < 4 cm 的 13 段只标了 2 段）。用 `label_contacts.py`（`--robot g1` 默认参数，手 `D_ON_HAND` 5 cm，a0d7c9e）重算手部，和原标注取并集；原标注的帧一帧不少，其余 7 个部位逐字节不变。手部接触帧 3371 → 5536（10 条 × 2 只手）；`ladder_62` 左手 56 → 387 帧、右手 221 → 403 帧。
  - 改动前的 sidecar 和元数据备份在 `4090-8:/data/miku/work/g1_ladder/`、`5090D-17:/data/miku/scratch/g1_ladder/`。
- 规模：861 条、813 个地形。
- 状态：未定稿。
- 派生集同步：
  - `parkour_rp1_v1`（5090D-17 `datasets/acp/`、5090D-17 `from_5090D-3/datasets/acp/`、4090-48-1 `datasets/acp/`）删掉同样两条和地形；RP1 的接触标注没动（ladder 手部是否也漏标没查）。
  - `acp_origin_reconstruct_g1_v1`（5090D-17）用同样的 `--categories` 份额重建：286 → 285 条，motions / terrains 和原来逐文件一致，只有权重按新时长重算（stairs ×1.0077，其余 ×0.9974）；`robot/` 保留，`BUILD.log` 末尾有说明。
  - 中间产物里这两条的 csv / png / npz / 视频也删了（5090D-17 `from_5090D-3/runs/{parkour_rp1,ladder_rp1}`、`scratch/terrain_catalog`，4090-16 `runs/parkour_render`）。
- 用在：`acp_origin_reconstruct_g1` 分支（MOTION_FOLDER = 本包，df2e3f8）。12-07 14:22 启动的 5090D-17 pipe_smoke 冒烟在改动之前就读完了数据，用的是原包。
