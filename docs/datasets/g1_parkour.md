# g1_parkour：ACP G1 动作数据集（G1 23 DoF 跑酷包）及其派生集

ACP G1 23 DoF 动作包（来源 AME2、PartyMimic、RoboParty、BONES-SEED、Motion Decode，包内 README 说明格式），50 Hz，按类别分目录 `motions/<类别>/`，每条带 `.contacts.npz`（9 个部位的逐帧接触）。
派生集：`parkour_rp1_v1`（RP1 重定向版，扁平 `motions/`）、`instinctmj_parkour_rp1`（`parkour_rp1_v1` 地形加深版，`motions/` 软链回 `parkour_rp1_v1`，DEEPEN.txt 记参数）及其训练子集 `instinctmj_parkour_rp1_train`（SUBSET.txt 记筛选条件，`motions/`/`terrains/` 软链回 `instinctmj_parkour_rp1`）、`acp_origin_reconstruct_g1_v1`（`acp_origin_reconstruct_g1` 分支用的 8 类按时间份额取样子集，`merge_datasets --categories`，f15c6d4）。
本地预览：`Datasets/miku_lib/miku_02_acp_g1/renders/`（`render_g1_dataset.py` 全量渲染，`index.csv`）；RP1 版 `Datasets/miku_lib/miku_02_acp_rp1/renders/`（`render_rp1_dataset.py`，857 条）。

---

## rp1_parkour/v2（原 instinctmj_parkour_rp1_train）：定稿，删掉缺文件的 ladder_60

- 云端：`5090D-17:/data/miku/datasets/instinctmj/sets/rp1_parkour/v2`（12-07 新布局，见 `docs/datasets/README.md`；旧目录 `datasets/instinctmj/acp/instinctmj_parkour_rp1_train` 迁移完成后删除）。
- 日期：12-07。
- 状态：**定稿**（12-07 用户定）。同一条线的母集 `parkour_rp1_v1`（训练过 parkour_rp1_s1_nograsp）→ `_archive/sets/rp1_parkour/v1`，状态「被取代」；`parkour_rp1_v1_train`（842 段，没训练过）→ 草稿 `_drafts/sets/rp1_parkour/v3`。
- 改动（用户同意的例外：发布版本原则上不原地改，这次因为定稿后还没用过）：`metadata.yaml` 删掉 `ladder_60__variety_tilt4_115010`（G1 包 12-07 已删，动作文件早就不存在，训练加载会找不到）和它独用的地形 29（`terrain_0064`，地形文件留着），827 → 826 条、789 → 788 个地形。`README.md` / `SUBSET.txt` 的统计没跟着改（README 写爬梯 11 条，实际 10）。
- 验证：改后 `yaml.safe_load` 通过，826 条动作和 788 个地形的文件全部存在，所有 `terrain_id` 引用都在 terrains 里；和改前快照 diff 只差这一条动作、一个地形和 `num_clips`。改前快照验证完已删（旧目录里还有原文件，迁移完成后一起删）。
- 注意：数据库 `miku_lib/miku_02_acp_rp1/metadata.yaml` 也还列着这条和 `stairs_slip_R_001__A300`（859 条，实际 857 个文件），没改。
- 用在：还没有训练用过。

## 12-07 搬进数据库 miku_lib（只改位置，内容不变）

- G1 包 → `5090D-17:/data/miku/miku_lib/miku_02_acp_g1/`（原 `5090D-17:/data/miku/Unitree_G1_Parkour_Dataset/g1 datasets` 整个目录 mv 过来）；渲染 `4090-8:/data/miku/renders/miku_01_g1/`（861 个 mp4 + `index.csv`）拷到 `miku_02_acp_g1/renders/`，日志改名 `renders/render.log`，两边 md5 一致。4090-8 上的渲染和数据包副本暂时没删。
- `instinctmj_parkour_rp1` → `5090D-17:/data/miku/miku_lib/miku_02_acp_rp1/`（mv）。
- `miku_02_acp_rp1` 全量渲染（同一天新做，之前只有 4090-16 `runs/parkour_render` 33 条、本机 12-06 抽样 181 条等零散预览，都没有全量）：`5090D-17:/data/miku/miku_lib/miku_02_acp_rp1/renders/`，857 个 mp4 + `index.csv` + `render.log`，按地形目录分 `<terrains 子目录>/<clip>.mp4`，和 G1 那份同样的相机、配色和 9 部位接触标注面板。脚本 `renders/render_rp1_dataset.py`（由 `render_g1_dataset.py` 改：机器人用 `assets/resources/acp_rp1/robot_24dof.xml`，-1.5 m 的加深地面画成棋盘格，中文字体 `5090D-17:/data/miku/tools/fonts/NotoSansSC-VF.ttf`，`motion_file` 不存在的条目跳过）。5090D-17 GPU 0、1，24 进程，230 s，857 ok / 0 失败；24 条全程没有接触帧（`precision_stepping` 的 gaps 6、narrow_boards 9、platforms 5、stepping_stones 4），没查原因。本机副本 `Datasets/miku_lib/miku_02_acp_rp1/renders/`。
- 发现：`miku_02_acp_rp1/metadata.yaml` 还列着 `ladder_60__variety_tilt4_115010` 和 `stairs_slip_R_001__A300`（859 条），这两条的 `motions/` 文件已随 `parkour_rp1_v1` 删掉，所以只渲了 857 条；metadata 没改。
- 旧路径都留了软链：`datasets/acp/instinctmj_parkour_rp1`、`Unitree_G1_Parkour_Dataset/g1 datasets`、`datasets/acp/acp_motions_g1_parkour_v1` 指向新位置；`instinctmj_parkour_rp1_train` 的 `motions/`/`terrains/` 直接改指 `miku_02_acp_rp1`。
- 验证：通过软链列 `instinctmj_parkour_rp1_train/motions`（1722 项）和 `acp_motions_g1_parkour_v1/motions`（17 个类别），G1 包文件数 3419 不变。

## g1_parkour_20261207（当前）

- 云端：`4090-8:/data/miku/datasets/Unitree_G1_Parkour_Dataset/g1 datasets`、`5090D-17:/data/miku/miku_lib/miku_02_acp_g1`（12-07 从 `5090D-17:/data/miku/Unitree_G1_Parkour_Dataset/g1 datasets` 搬来，旧路径留软链；两份逐文件一致；5090D-17 的 `~/Datasets/acp/acp_motions_g1_parkour_v1` 是指向它的软链）。渲染：`5090D-17:/data/miku/miku_lib/miku_02_acp_g1/renders/`（原 `4090-8:/data/miku/renders/miku_01_g1/`）。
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

## instinctmj_parkour_rp1_train：vaulting 14 条手部接触救不回来的 clip 删掉

- 云端：`5090D-17:/data/miku/datasets/instinctmj/acp/instinctmj_parkour_rp1_train`（`motions/`/`terrains/` 软链回 `instinctmj_parkour_rp1`，12-07 起实际位置 `miku_lib/miku_02_acp_rp1`，改动只在本目录的 `metadata.yaml`，不影响 `instinctmj_parkour_rp1` 或 `parkour_rp1_v1` 本身）。
- 日期：12-07。
- 相对上一版（841 条、797 个地形）：删掉 vaulting 类 14 条 clip（`EEI_Two_Hand_Vault_` 后缀 00006/00018/00022/00032/00058/00066/00082/00113/00148/00150/00156/00193/00235/00236）和它们各自独用的 8 个地形（165/194/279/281/341/352/370/380；00113、00150 两条各占两个手部通道，其余地形仍有其他 clip 在用）。
- 为什么：用 `label_contacts.py` 的 `a5bda4e`+`83d5575`（已有）+`0de0be4`（本次新增 `V_MAX_HAND`）三次修复后，`parkour_rp1_v1` vaulting 类 280 个手部通道（140 条 × 2 手）里仍有 16 个通道（这 14 条 clip）对着 G1 原始标注核对确认"该标没标"：rp1 重定向后手离箱子 3.98-9.69 cm（比另外已救回的 99 个通道差距更大），继续放宽 `D_ON_HAND`/`D_OFF_HAND`/`V_MAX_HAND` 边际收益很小（见 HISTORY 12-07 节），用户决定直接把这 16 个通道所在的 14 条 clip 从训练集删掉，而不是继续调阈值；只在训练子集删，不动 `instinctmj_parkour_rp1`/`parkour_rp1_v1` 本身（这两个数据集上这些 clip 的手部接触标注暂时保留原样，供以后需要比对或重新尝试时参考）。
- 开关 / 默认：无代码开关；用 `drop_4.py` 同款的文本内 YAML 编辑脚本（备份 `metadata.yaml.bak_<时间戳>`）删除，不改实际的 `.npz`/`.geoms.yaml` 文件（仍在 `instinctmj_parkour_rp1` 的 `motions/`/`terrains/` 里，只是 `instinctmj_parkour_rp1_train` 的 `metadata.yaml` 不再引用）。
- 规模：841 → 827 条，797 → 789 个地形（vaulting 140 → 126 条）。
- 状态：未定稿；`SUBSET.txt`、`README.md` 的条数统计这次没有同步改（只改了 `metadata.yaml`），下次重新生成该子集前需要注意。
- 验证：删除脚本自带一致性检查（`motion_files` 条数、`terrains` 条数、`terrain_id` 引用闭包）；删除后重新 `yaml.safe_load` 确认 14 条 clip 不在 `motion_files` 里、vaulting 计数 140→126、所有 `terrain_id` 仍在 `terrains` 列表里。没有重新训练验证。
- 实验效果：待补（下次用这个训练子集跑 vaulting 相关训练时看是否还有 instability）。
- 用在：`instinctmj_parkour_rp1_train` 自己（用途待查，没找到当前被哪个 `MOTION_FOLDER` 引用）。
