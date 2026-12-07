# 数据集归档记录

RP1 ACP 训练用的参考动作数据集都在云端服务器上（不进 git），这里记录每个场景每个版本：在哪、怎么来的、相对上一版改了什么、为什么改、状态、用在哪些合并训练集里。
本地 `datasets/<场景>/<版本>/`（git 忽略）放从云端拷下来的预览视频，场景名和本目录的文件名一致。

- 主副本：**12-07 起是新布局，见下一节「12-07 新布局」和对照表**。旧写法 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_<名字>`（12-07 起曾在 `5090D-17:/data/miku/datasets/instinctmj/acp/`，下面各节写的 5090D-3 / 5090D-4 `/data/miku/datasets/X` 都到 `5090D-17:/data/miku/datasets/instinctmj/X` 找，`raw/` 下的和 5090D-3 的 `amass-smplh-kit`、`amass_beam`、`amass_ladder`、`amass_stepstones`、`cimi4d_xmu` 到 `5090D-17:/data/miku/miku_lib/raw_datasets/` 找，`amass-smplh-kit_rp1_{stairs,slope}_videos` 在对应数据集的 `renders/`；`/data/miku/runs/X` 在 `5090D-17:/data/miku/runs/instinctmj/X`）（训练格式，TerrainMotion：`metadata.yaml` + `motions/*.npz`（+ `.contacts.npz`）+ `terrains/`）。
- 12-07 清理后：BONES-SEED RP1 库 `rp1_soma_uniform_seed_nomirror_50hz` 在 `5090D-17:/data/miku/miku_lib/raw_datasets/boneseed_soma_rp1_50hz/`；`acp_rp1_work/`、`_excluded/`、`20251116_50cm_kneeClimbStep1/`、梯子非定稿成品（`rp1_ladder_lean*`、`rp1_ladder_top_*`）已从 `datasets/instinctmj/` 删除，下面各节提到的这些目录只是历史记录（部分在 `from_5090D-2/3` 里还有原件）。
- 12-07 第二次清理（`datasets/instinctmj/acp/` 189 项 → 102 项，6.1 G → 1.8 G）：删掉没定稿的合并集 v1–v7、v9、v12、v17–v22（连同 `_train`/`_holdout`/`_pits`）、v23 的切分变体、`v25__prev`、加 amass_stairs 之前的 6 个旧合并集；来源版本删了 `rp1_50hz`、`rp1_smoke`、`beam_smoke_v0`、`beam_v1`、`beam_v4`、`amass_stairs_v1`、`ladder_v3`（含 `__5090D-3`）、`ladder_v4`、`ladder_mixamo_v1`、`lafan_v1/v2/v5`、`stepstones_v5/v8/v9/v11`、`vault_yzq_v1`、`exp_v16_*`。没有留任何副本（当时打的非 npz 小文件包也按用户要求删了）。外层：`amass-smplh-kit_rp1_stairs` 搬到 `miku_lib/raw_datasets/`，`amass-smplh-kit_rp1_slope` 删掉，外层的 v8 和 `lafan1_g1_unitree` 兼容软链删掉（真实目录不变）。下面各节里这些版本的云端位置已不存在。
- 原始数据和源动捕：`5090D-4` / `5090D-3` 的 `/data/miku/datasets/raw/`、`/data/miku/datasets/amass*`，工作目录 `/data/miku/datasets/acp_rp1_work/`，原始重定向和渲染 `/data/miku/runs/`。
- 定稿的数据集目录里有 `README.md`，多数旁边有 `.tar.zst` + `.sha256`；修复类中间版只有 `FIX_NOTES.md`。
- 日期一律北京时间（2026 年）。查不到的写"不明"。

## 12-07 新布局（parts / sets / _drafts / _archive）

用户 12-07 批准，规则见上级 `AGENTS.md`「数据集版本」。`5090D-17:/data/miku/datasets/instinctmj/`（`~/Datasets`）：

- `parts/<机器人>/<地形>/vN/`：地形组件；`sets/<机器人>_<用途>/vN/`：训练集。发布区，只读。
- `_drafts/`：草稿（可改，正式训练拒绝读）；`_archive/`：退役（被取代 / 弃用，保留数据，只读，正式训练拒绝读）。
- `MANIFEST.tsv`：每个版本一行（位置、状态、旧名、文件数、大小、内容哈希）；每个版本目录有 `VERSION.md`。版本号沿用旧号（合并集 vN = `sets/rp1_main/vN`）。
- 版本之间用硬链接共用文件。旧的 `datasets/instinctmj/acp/` 12-07 删除；旧压缩包（17 个，存的是旧目录名）随之删除，定稿版本之后按新名重新打包。
- 不是训练版本的构建输入移到 `runs/instinctmj/retarget/`：`beam_amass/acp_beam_batch_v1`、`acp_beam_rp1_batch_v1`（含 `_backup_raw*` 收窄前原始输出）、`ladder/rp1_ladder_stair_{lean20,lean25,lean30,lean25_s08}`（ladder_v5 的输入，各带 README + `.tar.zst`）。
- 下面各场景文件里写的旧路径（`5090D-4 / 5090D-17:/data/miku/datasets/acp/X`），按下表找新位置。`_train` / `_holdout` 切分在对应版本的 `splits/train`、`splits/holdout`。没列出的旧版本 12-07 之前已经删了。

### 新旧名对照

| 新路径（`~/Datasets/` 下） | 旧名（`acp/` 下） | 区 | 状态 |
|---|---|---|---|
| `_archive/parts/rp1/beam_amass/v2` | `acp_motions_rp1_beam_v2` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/beam_amass/v3` | `acp_motions_rp1_beam_v3` | 退役区 `_archive/` | 被取代 |
| `parts/rp1/beam_kit/v1` | `acp_motions_rp1_beam_mocap_v1` | 发布区 | 在用 |
| `parts/rp1/beam_kit_w30/v1` | `acp_motions_rp1_beam_mocap_wide_v1` | 发布区 | 定稿 |
| `_archive/parts/rp1/box_boneseed/v1` | `acp_motions_rp1_box50_v1` | 退役区 `_archive/` | 被取代 |
| `parts/rp1/box_boneseed/v2` | `acp_motions_rp1_box50_v2` | 发布区 | 在用 |
| `_archive/parts/rp1/box_hhtools/v1` | `acp_motions_rp1_parkour_v1` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/box_hhtools/v2` | `acp_motions_rp1_parkour_v2` | 退役区 `_archive/` | 被取代 |
| `parts/rp1/box_hhtools/v3` | `acp_motions_rp1_parkour_v3` | 发布区 | 在用 |
| `parts/rp1/climb/v1` | `acp_motions_rp1_climb_yzq_v1` | 发布区 | 在用 |
| `_archive/parts/rp1/flat_lafan1/v3` | `acp_motions_rp1_lafan_v3` | 退役区 `_archive/` | 被取代 |
| `parts/rp1/flat_lafan1/v4` | `acp_motions_rp1_lafan_v4` | 发布区 | 在用 |
| `_archive/parts/rp1/getup/v1` | `acp_motions_rp1_getup_v1` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/ladder/v1` | `acp_motions_rp1_ladder_v1` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/ladder/v2` | `acp_motions_rp1_ladder_v2` | 退役区 `_archive/` | 被取代 |
| `parts/rp1/ladder/v5` | `acp_motions_rp1_ladder_v5` | 发布区 | 在用 |
| `_archive/parts/rp1/stairs_amass/v2` | `acp_motions_rp1_amass_stairs_v2` | 退役区 `_archive/` | 被取代 |
| `parts/rp1/stairs_amass/v3` | `acp_motions_rp1_amass_stairs_v3` | 发布区 | 在用 |
| `parts/rp1/stairs_boneseed/v1` | `acp_motions_rp1_stairs_v1` | 发布区 | 在用 |
| `_archive/parts/rp1/stepstones/v1` | `acp_motions_rp1_stepstones_v1` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/stepstones/v10` | `acp_motions_rp1_stepstones_v10` | 退役区 `_archive/` | 被取代 |
| `parts/rp1/stepstones/v13` | `acp_motions_rp1_stepstones_v13` | 发布区 | 在用 |
| `_drafts/parts/rp1/stepstones/v14` | `acp_motions_rp1_stepstones_v13_pits` | 草稿 `_drafts/` | 草稿 |
| `_archive/parts/rp1/stepstones/v2` | `acp_motions_rp1_stepstones_v2` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/stepstones/v3` | `acp_motions_rp1_stepstones_v3` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/stepstones/v4` | `acp_motions_rp1_stepstones_v4` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/stepstones/v6` | `acp_motions_rp1_stepstones_v6` | 退役区 `_archive/` | 被取代 |
| `_archive/parts/rp1/stepstones/v7` | `acp_motions_rp1_stepstones_v7` | 退役区 `_archive/` | 被取代 |
| `parts/rp1/vault_pko/v1` | `acp_motions_rp1_vault_yzq_full_v1` | 发布区 | 在用 |
| `parts/rp1/vault_stk4/v1` | `acp_motions_rp1_vault_yzq_stk4_v1` | 发布区 | 在用 |
| `_archive/sets/g1_main/v1` | `acp_origin_reconstruct_g1_v1` | 退役区 `_archive/` | 被取代 |
| `sets/g1_main/v2` | `acp_origin_reconstruct_g1_v2` | 发布区 | 在用 |
| `_archive/sets/rp1_main/v10` | `合并集 v10` | 退役区 `_archive/` | 被取代 |
| `_archive/sets/rp1_main/v11` | `合并集 v11` | 退役区 `_archive/` | 被取代 |
| `_archive/sets/rp1_main/v13` | `合并集 v13` | 退役区 `_archive/` | 被取代 |
| `_archive/sets/rp1_main/v14` | `合并集 v14` | 退役区 `_archive/` | 被取代 |
| `_archive/sets/rp1_main/v15` | `合并集 v15` | 退役区 `_archive/` | 被取代 |
| `_archive/sets/rp1_main/v16` | `合并集 v16` | 退役区 `_archive/` | 被取代 |
| `_archive/sets/rp1_main/v23` | `合并集 v23` | 退役区 `_archive/` | 被取代 |
| `sets/rp1_main/v24` | `合并集 v24` | 发布区 | 在用 |
| `sets/rp1_main/v25` | `合并集 v25` | 发布区 | 定稿 |
| `_drafts/sets/rp1_main/v26` | `合并集 v24_pits` | 草稿 `_drafts/` | 草稿 |
| `_archive/sets/rp1_main/v8` | `合并集 v8` | 退役区 `_archive/` | 被取代 |
| `_archive/sets/rp1_parkour/v1` | `parkour_rp1_v1` | 退役区 `_archive/` | 被取代 |
| `sets/rp1_parkour/v2` | `instinctmj_parkour_rp1_train` | 发布区 | 定稿 |
| `_drafts/sets/rp1_parkour/v3` | `parkour_rp1_v1_train` | 草稿 `_drafts/` | 草稿 |

## 场景

| 场景 | 说明 | 最新版本 | 当前训练用 | 主副本 |
|---|---|---|---|---|
| [parkour](parkour.md) | hhtools parkour 动捕 PKO001/002 跨箱（几乎不撑手） | parkour_v3 | parkour_v3 | 5090D-4 `acp/` |
| [box50](box50.md) | BONES-SEED 上下约 50 cm 箱子 | box50_v2 | box50_v2 | 5090D-4 `acp/` |
| [stairs](stairs.md) | BONES-SEED 规则楼梯（踏面比脚短） | stairs_v1 | stairs_v1（权重减半） | 5090D-4 `acp/` |
| [amass_stairs](amass_stairs.md) | AMASS KIT 真实楼梯，悬空踏板 | amass_stairs_v3 | amass_stairs_v3 | 5090D-4 `acp/` |
| [stepstones](stepstones.md) | AMASS KIT/EKUT 梅花桩 | stepstones_v13（浅坑，未定稿） | stepstones_v13 | 5090D-4 `acp/` |
| [lafan](lafan.md) | LAFAN1 平地动作（GMR → RP1）；Unitree 官方 G1 版 miku_lafan_g1（原始 CSV + 渲染） | lafan_v5（弃用） | lafan_v4（合并集里只留 walk，175 段） | 5090D-4 `acp/`；G1 版 5090D-17 `miku_lib/` |
| [ladder](ladder.md) | 爬梯：soma 流水线、Mixamo、BONES-SEED、KIT ladder_big | ladder_mixamo_v1（未定稿） | ladder_v5（流水线 v10） | 5090D-4 `acp/`、`rp1_ladder_stair_*` |
| [beam](beam.md) | 平衡木：KIT 梁上动捕（旧版是平地行走收窄） | beam_mocap_v1 | beam_mocap_v1 | 5090D-4 `acp/` |
| [getup](getup.md) | BONES-SEED 躺地起身 | getup_v1 | 不用 | 5090D-4 `acp/` |
| [vault](vault.md) | yzq 的 RP1 parkour 重定向：撑越 | vault_yzq_stk4_v1（未定稿） | vault_yzq_full_v1 + vault_yzq_stk4_v1 | 5090D-4 `acp/` |
| [climb](climb.md) | 双手撑上高箱（yzq stk4）；攀岩墙 CIMI4D 等原始数据 | climb_yzq_v1（未定稿） | climb_yzq_v1 | 5090D-4 `acp/`；攀岩 5090D-3 |
| [php](php.md) | Perceptive Humanoid PHP（yzq 的 RP1 版、官方 G1 版），原始数据 | php_rp1_yzq_20261128 | 不用（部分经 climb_yzq 进入） | 5090D-4 `raw/` |
| [g1_parkour](g1_parkour.md) | ACP G1 23 DoF 跑酷动作包（863 → 861 条）及派生的 parkour_rp1_v1、acp_origin_reconstruct_g1_v1 | g1_parkour_20261207（未定稿） | acp_origin_reconstruct_g1 分支 | 4090-8、5090D-17 |
| [training_mix](training_mix.md) | 合并训练集 `..._amassstairs_vN` 和 `exp_*` 子集 | v24（未定稿） | v24 | 5090D-4 `acp/` |

## 合并训练集 ↔ MOTION_FOLDER 提交

`MOTION_FOLDER` 在 `src/instinct_mj/tasks/acp/config/rp1/acp_tracking_cfg.py`，12-07 起是 `~/Datasets/sets/rp1_main/vN`（8214dcd；之前是 `~/Datasets/acp/acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_vN`，下表的提交都是旧路径）。每版组成见 [training_mix.md](training_mix.md)。

| 版本 | MOTION_FOLDER 提交 | 相对上一个训练版本 |
|---|---|---|
| v24 | 642c666 | v23 去掉 php high / lowclimb 和 climbing_up_down（89 段），它们的时长占比给梯子（20.1 %）；配合时长先验 |
| v23 | 7578ffa（acp_reconstruct 上是 ce4274a） | v21 的片段，时长占比 梯子 13.4 / amass_stairs 13.1 % |
| v22 | 07fdcd6（dac3041） | v21 的片段，换一组时长占比 |
| v21 | 19a462a（eb73bfa） | v20 去掉 vault_yzq_full_v1，来源权重按目标时长占比定 |
| v20 | 901bdf9 | v19 + climb_yzq_v1（174）+ vault_yzq_stk4_v1（40），各 10.6% |
| v19 | 0ca91b0 | v18 + vault_yzq_full_v1（41），13.4% |
| v18 | efd9202 | v16，梅花桩 → stepstones_v13（浅坑 0.15 m） |
| v17 | —（没切） | v16，梯子 → ladder_mixamo_v1 |
| v16 | 63957be | v15，stairs_v1 权重减半 |
| v15 | bf6009e | v14 去掉 5 段跪地/深蹲 LAFAN |
| v14 | 34e30ae | v13，梯子 ladder_v2 → ladder_v5 |
| v13 | 0ccf3b0（54b666e 修复） | v11，梅花桩 → stepstones_v10（坑 + 加大石头） |
| v12 | —（弃用） | v11，梅花桩 → stepstones_v8 |
| v11 | ea34211 | v10，梅花桩 → stepstones_v7（不用 IK） |
| v10 | 7ecc1ea | v8，LAFAN 只留 walk（v9），平衡木 → beam_mocap_v1 |
| v8 | 0a6d1b9 | v4，全部来源修跳帧（v5–v7）+ 删 LAFAN 的 obstacles/dance/fight |
| v4 | b2a36ad | v3，梯子 ladder_v1 → ladder_v2（加平台） |
| v3 | 1ef9f90 | v2，LAFAN 整 take → 切段 lafan_v3 |
| v2 | db55c1f | v1，重配采样比例 |
| v1 | 04503ec | + amass_stairs_v2 |
| ..._lafan_ladder_beam_v2 | 5ff45ca | beam_v1 → beam_v2 |
| ..._lafan_ladder_beam_v1 | 0b49f00 | + beam_v1 |
| ..._lafan_ladder_v1 | 232f5c9 | + ladder_v1 |
| ..._stepstones_lafan_v1 | 3f23f5b | − getup，+ lafan_v2 |
| ..._stepstones_getup_v1 | fdd219d | + getup_v1 |
| parkour_box50_stairs_stepstones_v1 | 4227bb9 | + stepstones_v1 |
| parkour_box50_stairs_v1 | 691601f | + stairs_v1 |
| parkour_box50_v1 | 2c50320 | + box50_v1 |
| parkour_v1 | a3e335e | 第一个 RP1 训练集 |

## 约定

1. **新版本数据集产出后，必须在对应场景文件里加一节**（新版本放最上面），写清：云端目录（机器:绝对路径，有 `.tar.zst` / NAS 包也写）、日期、来源和生成方式（脚本、commit、关键参数）、**相对上一版改了什么、为什么改**、规模、状态（定稿 / 未定稿 / 弃用）、用在哪些合并训练集里、本地预览目录。状态变了（定稿、弃用、并入合并集）回来更新那一节。
2. 新的合并训练集：在 `training_mix.md` 的对照表和组成表里加一行、写一节；切了 `MOTION_FOLDER` 的同时更新本文件的对照表。
3. 新场景：新建 `docs/datasets/<场景>.md`，在上面的场景表里加一行，本地预览放 `datasets/<场景>/<版本>/`。
4. 版本号只增不复用。注意流水线版本和训练格式版本可能不同（梯子），重名的目录（如 5090D-3 和 5090D-4 的 `ladder_v3`）要在文档里写明。
5. 别人的数据（yzq、luohy 等）只读，拷到自己目录下再用，文档里写清原路径和属主。
