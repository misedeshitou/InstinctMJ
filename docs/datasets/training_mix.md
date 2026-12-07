# training_mix：合并训练集（RP1 MOTION_FOLDER）

全名 `acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_vN`，下文简写 **vN**；更早的几个按各自全名写。
- 主副本：`5090D-4:/data/miku/datasets/acp/`（每版目录里有 `SOURCES.txt`：来源目录、段数、每段权重、来源 metadata.yaml 的 sha256；v8 起有 `EXCLUDED.txt`；v9 起有 `build_vN.sh`；v10–v17 有 README）。
- 生成：`scripts/acp/merge_datasets.py`（`--weights`、`--exclude` 删片段时保持该来源总权重、`--link` 用软链接）；`split_holdout.py` 生成 `_train` / `_holdout`（每个来源按 take 留出约 15%，seed 0，训练部分权重按来源重新缩放、占比不变；v5 起沿用 v3 的留出 take）。
- 训练读 `MOTION_FOLDER`（`src/instinct_mj/tasks/acp/config/rp1/acp_tracking_cfg.py`，注释里有每版说明），或者环境变量 `ACP_DATASET`。
- "占比"：v20 及以前指采样权重占比（metadata 里 weight 之和）；v21 起指时长占比（Σ 权重 × 时长）。642c666 起，采样器先验（`return_clip_weights_by_time`，默认开）也按时长占比分配。在这之前，采样器实际按权重占比分配。
本地预览：`datasets/training_mix/<版本>/`。

## 版本 ↔ MOTION_FOLDER 提交

| 版本 | 日期 | 段数（train / holdout） | MOTION_FOLDER 提交 | 状态 |
|---|---|---|---|---|
| v25 | 12-06 22:21 | 647（没切分） | 没切过（代码默认仍是 v24） | **定稿**（12-07 用户定），没训练过 |
| v24_pits | 12-06 20:32 | 720（没切分） | 没切过 | 未定稿，没训练过，没有记录（只有 DEEPEN.txt） |
| v24 | 12-04 11:15 | 720（没切分） | 642c666 | **当前**，未定稿 |
| v23 | 12-03 19:46 | 809（725 / 84） | 7578ffa（acp_reconstruct：ce4274a） | 未定稿 |
| v22 | 12-03 19:39 | 809（725 / 84） | 07fdcd6（dac3041） | 未定稿 |
| v21 | 12-03 19:34 | 809（725 / 84） | 19a462a（eb73bfa） | 未定稿 |
| v20 | 12-03 17:51 | 850（766 / 84） | 901bdf9 | 未定稿 |
| v19 | 12-03 16:54 | 636（552 / 84） | 0ca91b0 | 未定稿 |
| v18 | 12-03 13:41 | 595（511 / 84） | efd9202 | 未定稿 |
| v17 | 12-03 13:08 | 581（500 / 81） | 没切过 | 未定稿，没训练 |
| v16 | 12-02 19:32 | 595（511 / 84） | 63957be | 定稿 |
| v15 | 12-02 15:00 | 595（511 / 84） | bf6009e | 定稿 |
| v14 | 12-02 10:51 | 600（516 / 84） | 34e30ae | 定稿 |
| v13 | 12-01 18:12 | 615（531 / 84） | 0ccf3b0（+ 修复 54b666e） | 定稿 |
| v12 | 12-01 13:44 | 615 | 没切过 | 弃用 |
| v11 | 12-01 01:21 | 615（531 / 84） | ea34211 | 定稿 |
| v10 | 12-01 00:47 | 618（534 / 84） | 7ecc1ea | 定稿 |
| v9 | 11-30 18:49 | 611（528 / 83） | 没切过 | 中间版 |
| v8 | 11-30 14:57 | 957（816 / 141） | 0a6d1b9 | 定稿 |
| v5 / v6 / v7 | 11-29 | 1318（1122 / 196） | 没切过 | 中间版（修跳帧） |
| v4 | 11-29 13:26 | 1318 | b2a36ad | 用过 |
| v3 | 11-28 21:19 | 1307（1111 / 196） | 1ef9f90 | 用过 |
| v2 | 11-28 21:05 | 472 | db55c1f | 用过 |
| v1 | 11-28 20:53 | 472 | 04503ec | 用过 |
| ..._lafan_ladder_beam_v2 | 11-28 20:14 | 292 | 5ff45ca | 用过 |
| ..._lafan_ladder_beam_v1 | 11-28 19:30 | 294 | 0b49f00 | 用过 |
| ..._lafan_ladder_v1 | 11-28 15:34 | 258 | 232f5c9 | 用过 |
| ..._stepstones_lafan_v1 | 11-28 15:04 | 226 | 3f23f5b | 用过 |
| parkour_box50_stepstones_lafan_v1 | 11-28 10:36 | 187 | 没切过 | 中间版 |
| ..._stairs_stepstones_getup_v1 | 11-28 10:35 | 182 | fdd219d | 用过 |
| parkour_box50_stairs_stepstones_v1 | 11-28 00:44 | 174 | 4227bb9 | 用过 |
| parkour_box50_stairs_v1 | 11-27 20:54 | 134 | 691601f | 用过 |
| parkour_box50_v1 | 11-27 16:12 | 100 | 2c50320 | 用过 |
| parkour_v1（单来源） | 11-16 | 24 | a3e335e | 用过 |
| rp1_50hz（G1 → RP1） | 11-15 | 不明 | 6236f31 | 弃用 |

压缩包：v10、v11、v13、v14、v15、v16 在 5090D-4 有 `.tar.zst`；v14、v15 也在 4090-B NAS `/mnt/nas/miku/datasets/`。v17–v23 没打包，只在 5090D-4（别的机器训练前要拷过去）。其他副本：5090D-3 有 v1–v4、v8、v11、v15、v16；4090-9 有 v11、v14、v15、v16。

12-07 起 5090D-17 上只留 v8、v10、v11、v13–v16（定稿）、v23（v24 软链到它）、v24、v24_pits、v25；其余版本已删，没有副本（见 README）。

## 每版组成（来源版本：段数，占比）

v2 起的比例约定（v2–v15）：amass_stairs : LAFAN : box50 : stepstones : stairs : beam : ladder : parkour = 0.7 : 1.5 : 0.4 : 1 : 0.3 : 0.7 : 1 : 1，即 10.6 / 22.7 / 6.1 / 15.2 / 4.5 / 10.6 / 15.2 / 15.2 %。换某个来源时保持它的占比（重算每段权重）。

| 版本 | parkour | box50 | stairs | stepstones | lafan | ladder | beam | amass_stairs | 新增 |
|---|---|---|---|---|---|---|---|---|---|
| v24（时长占比） | v3, 11.9% | v2, 3.7% | v1, 0.8% | v13, 12.2% | v4, 15% | v5, **20.1%** | mocap_v1, 7.9% | v3, 12.9% | climb_yzq 85 段 **5.4%**（去掉 php high / lowclimb、climbing_up_down）；vault_stk4 10% |
| v23（时长占比） | v3, 12% | v2, 3.7% | v1, 0.8% | v13, 12% | v4, 15% | v5, **13.4%** | mocap_v1, 8% | v3, **13.1%** | climb_yzq 12%；vault_stk4 10% |
| v22（时长占比） | v3, 12% | v2, 7.3% | v1, 1.7% | v13, 12% | v4, 15% | v5, 12% | mocap_v1, 8% | v3, 10% | climb_yzq 12%；vault_stk4 10% |
| v21（时长占比） | v3, 14.5% | v2, 4.0% | v1, 0.9% | v13, 12% | v4, 15% | v5, 10% | mocap_v1, 8% | v3, 7.1% | climb_yzq 18.4%；vault_stk4 10%；**去掉 vault_full** |
| v20 | v3 24, 10.6% | v2 76, 4.2% | v1 34, 1.6% | **v13** 37, 10.6% | v4 175, 15.9% | v5 28, 10.6% | mocap_v1 41, 7.4% | v3 180, 7.4% | vault_full 41 10.6%；**climb_yzq 174 10.6%；vault_stk4 40 10.6%** |
| v19 | v3, 13.4% | v2, 5.4% | v1, 2.0% | v13, 13.4% | v4 175, 20.1% | v5, 13.4% | mocap_v1, 9.4% | v3, 9.4% | **vault_yzq_full_v1 41, 13.4%** |
| v18 | v3, 15.5% | v2, 6.2% | v1, 2.3% | **v13**, 15.5% | v4 175, 23.3% | v5, 15.5% | mocap_v1, 10.9% | v3, 10.9% | |
| v17 | v3, 15.5% | v2, 6.2% | v1, 2.3% | v10, 15.5% | v4 175, 23.3% | **mixamo_v1 14**, 15.5% | mocap_v1, 10.9% | v3, 10.9% | |
| v16 | v3, 15.5% | v2, 6.2% | v1, **2.3%** | v10, 15.5% | v4 175, 23.3% | v5, 15.5% | mocap_v1, 10.9% | v3, 10.9% | |
| v15 | v3 | v2 | v1 | v10 | v4 **175** | v5 | mocap_v1 | v3 | |
| v14 | v3 | v2 | v1 | v10 | v4 180 | **v5 28** | mocap_v1 | v3 | |
| v13 | v3 | v2 | v1 | **v10** 37 | v4 180 | v2 43 | mocap_v1 | v3 | |
| v12 | v3 | v2 | v1 | **v8** 37 | v4 180 | v2 | mocap_v1 | v3 | |
| v11 | v3 | v2 | v1 | **v7** 37 | v4 180 | v2 | mocap_v1 | v3 | |
| v10 | v3 | v2 | v1 | v4 40 | v4 180 | v2 | **mocap_v1** 41 | v3 | |
| v9 | v3 | v2 | v1 | v4 | v4 **180** | v2 | v3 34 | v3 | |
| v8 | v3 | v2 | v1 | v4 | v4 **526** | v2 | v3 | v3 | |
| v7 | **v3** | **v2** | v1 | **v4** | **v4** 887 | v2 | **v3** | **v3** | |
| v6 | v2 | v1 | v1 | **v3** | v3 887 | v2 | v2 | v2 | |
| v5 | **v2** | v1 | v1 | **v2** | v3 887 | v2 | v2 | v2 | |
| v4 | v1 | v1 | v1 | v1 | v3 887 | **v2** 43 | v2 | v2 | |
| v3 | v1 | v1 | v1 | v1 | **v3** 887 | v1 32 | v2 34 | v2 180 | |
| v2 | 15.2% | 6.1% | 4.5% | 15.2% | v2 52, 22.7% | 15.2% | 10.6% | 10.6% | （重配比例） |
| v1 | v1 24, 4.0% | v1 76, 12.7% | v1 34, 5.7% | v1 40, 6.7% | v2 52, 30% | v1 32, 5.3% | v2 34, 5.7% | **v2 180, 30.0%** | |

v3–v15 的占比都和 v2 相同（表里省略）。粗体 = 这一版改动的地方。v21–v23 的百分比是 train 部分的**目标时长占比**（权重 × 平均片段时长；采样到的片段会播完），不是权重占比。

## 每版说明（新的在上）

### v25（12-06，定稿）
- = v24 删掉 74 段（`lafan_walk3_*` 51、`lafan_walk4_*` 13、`teaser_*` 9、`php_*` 1，剩 646 段 / 536 个地形），再把 vault 换掉：去掉 `vault_yzq_stk4_v1` 的 40 段（总权重 132.551），加 `vault_yzq_full_v1` 整条未切的 41 段（每段权重 3.232944）。共 647 段、537 个地形。地形没有加深（从 v24 派生，不是 v24_pits）。
- 构建：没有构建脚本，`SOURCES.txt` 记了来源和删改；`motions/`、`terrains/` 是逐文件指向 v23 和 `vault_yzq_full_v1` 的软链。有 README。
- 云端：`5090D-17:/data/miku/datasets/instinctmj/acp/..._amassstairs_v25`；数据库 `miku_lib/miku_01_rp1/acp_v25` 是它的渲染预览。
- 状态：**定稿**（12-07 用户定）。没打包。12-07 盘点时所有机器上都没有用它训练过的 run；代码默认 `MOTION_FOLDER` 还是 v24。

### v24_pits（12-06，没有记录）
- 动作和 v24 相同（`motions/` 软链到 v24），只改地形：`DEEPEN.txt` 记 floor top −1.5 m、680 个箱子向下延伸到 −1.6 m、删 78 块地面、重写 635 个地形。为什么改没有记录，没训练过。状态：未定稿。

### v24（12-04，当前）
- = v23 去掉 climb_yzq_v1 的 89 段：php_highclimb 40、php_lowclimb（含 left / right）40、climbing_up_down 9。它们在 v23 里的时长占比 6.64 % 全部给梯子：梯子每段权重 ×1.492154，其他片段的权重不变。
- 时长占比（Σ 权重 × 时长）：梯子 20.1、LAFAN 15.0、amass_stairs 12.9、梅花桩 12.2、parkour_v3 11.9、vault_stk4 10.0、平衡木 7.9、climb_yzq 5.4、box50 3.7、stairs_v1 0.8 %。按 1 s bin 算（时长先验的实际值）梯子是 19.5–20.2 %。720 段，113.4 min（v23 是 809 段，133.6 min）。
- 为什么：gpolicy cdist / nocdist s1 训到 m30000 时，PHP high / lowclimb（80 段）和 climbing_up_down 的成功率都是 0（nocdist 的 climbing_up_down 0.08）。梯子同时是最差的一项（0 / 224）。用户 12-04 要求删掉这些片段，把占比全部给梯子，并配合时长先验（642c666）使用。
- 构建：目录里的 `build_v24.sh`，从 v23 目录派生，不重新合并（来源目录不在 4090-48-1 上）。复用 `split_holdout.write_split` 写 metadata：只保留用到的 546 个地形并重新编号；`motions` / `terrains` 是指向 v23 目录的软链接；`REMOVED_FROM_V23.txt` 列出删掉的片段，`EXCLUDED.txt` = v23 的排除列表 + 这 89 段。地块检查通过（720 段都在各自地块内，最小间隙 2.77 m）。没切 train / holdout（gpolicy 的训练本来就用全集）。
- 云端：`5090D-4:/data/miku/datasets/acp/..._amassstairs_v24`，`4090-48-1` 上同路径也有一份，两份 metadata.yaml 的 sha256 都是 `ee6d41cc…`。依赖同一台机器上的 v23 目录，所以不要删 v23。状态：未定稿，没打包。
- 用在：acp_reconstruct 642c666 起的默认 MOTION_FOLDER。

### v23（12-03）
- = v21 的片段，目标时长占比：LAFAN 15、梯子 13.4、amass_stairs 13.1、梅花桩 12、climb_yzq 12、parkour_v3 12、vault_stk4 10、平衡木 8 %；box50 / stairs_v1 按 v20 的比例分剩下的 4.5 %（3.7 / 0.8 %）。
- 为什么：用户 12-03 给的时长占比，梯子和楼梯比 v22 再多一点。
- 构建：目录里的 `build_v23.sh`。云端：`5090D-4:/data/miku/datasets/acp/..._amassstairs_v23`（1618 个 npz）。状态：未定稿，没打包。
- 用在：acp-scan-soft 7578ffa 起、acp_reconstruct ce4274a（12-04 cherry-pick）起的默认 MOTION_FOLDER。

### v22（12-03）
- = v21 的片段，换一组目标时长占比：LAFAN 15、梅花桩 / 梯子 / climb_yzq / parkour_v3 各 12、amass_stairs 10、vault_stk4 10、平衡木 8 %；box50 / stairs_v1 分剩下的 9 %（7.3 / 1.7 %）。
- 为什么：用户 12-03 调占比。构建：`build_v22.sh`。状态：未定稿，被 v23 取代。

### v21（12-03）
- = v20 去掉 `vault_yzq_full_v1`（41 段整条撑越，有穿模、速度尖峰没修），来源权重改成按 train 部分的**目标时长占比**定：梅花桩 12、梯子 10、平衡木 8、LAFAN 15、vault_stk4 10 %；climb_yzq / parkour_v3 / amass_stairs / box50 / stairs_v1 按 v20 比例分剩下的 45 %（18.4 / 14.5 / 7.1 / 4.0 / 0.9 %）。片段、LAFAN 剔除、留出 take 同 v20。
- 为什么：用户 12-03 要求按时长而不是采样权重来定各类动作的比例（长片段被采到一次会播很久，权重占比低估了它的实际训练时间）。
- 构建：`build_v21.sh`。状态：未定稿，被 v22 / v23 取代。

### v20（12-03）
- = v19 + yzq stk4 库的 climb 组（`climb_yzq_v1`，174 段）和 vault 组（`vault_yzq_stk4_v1`，40 段）。两个新来源各占一份 = parkour_v3 的总权重（199.7），各 10.6%；v19 的片段、权重、LAFAN 剔除、留出 take 全不变，新片段全部进 train。
- 为什么：用户要求"把 climb 和 vault 加入数据集"，补双手撑上箱、撑越的动作。
- 构建：训练集目录里的 `build_v20.sh`，worktree `InstinctMJ-climb`（代码 = 7578ffa；12-07 起 `work/v*build` 和这些 worktree 都已删除，构建脚本只留训练集目录里那份）；check_tile_fit 通过。调占比改 build_v20.sh 里的 SHARE 后重建。
- 状态：未定稿（没 README、没打包、只在 5090D-4）。

### v19（12-03）
- = v18 + `vault_yzq_full_v1`（41 段整条撑越，全部进 train），总权重 = parkour_v3（每段 4.870658），其他份额 ×6.6/7.6，vault 13.4%。
- 为什么：用户要求把撑越数据加进训练集；Stage 3 vault 地形需要手撑的参考。
- 已知问题：vault 段过箱穿模、速度尖峰没修（build 里 fix_start_glitch check 是 `|| true`）。
- 构建：训练集目录里的 `build_v19.sh`，worktree `InstinctMJ-vault`（代码 = 0ca91b0，已删）。状态：未定稿。

### v18（12-03）
- = v16 只把梅花桩换成 `stepstones_v13`（坑底 1.5 m → 0.15 m，浅坑）；片段、动作、权重、LAFAN 剔除、留出都同 v16，只有 37 个梅花桩地形不同。（v17 没训练，所以基于 v16。）
- 为什么：梅花桩成功率最低，多是掉坑；用户要求训练数据里的梅花桩改为浅坑。
- 构建：训练集目录里的 `build_v18.sh`（+ `build_v18.log`），worktree `InstinctMJ-shallow`（代码 = efd9202，已删）。状态：未定稿。

### v17（12-03，没训练）
- = v16 把 `ladder_v5` 换成 `ladder_mixamo_v1`（14 段，每段权重 14.264069，梯子仍 15.5%）；留出 incl_one_x2 和它的镜像。
- 为什么：用户要求用 Mixamo _fix 梯子数据替换 Stage 1 的梯子数据，新做一版、旧版保留。
- 问题：梯子 14 段全部过不了 body 速度尖峰检查（骨盆最高 6.1 m/s），等用户决定；MOTION_FOLDER 没切过来。
- 构建：训练集目录里的 `build_v17.sh`（12-07 把 `summary.py`、`glitch_ladder_mixamo.yaml`、`src_renamed/` 也一起放进去了），worktree `InstinctMJ-v17` @4cfa351（已删）。

### v16（12-02，定稿）
- = v15，stairs_v1 每段权重减半（1.762032 → 0.881016，4.5% → 2.3%），其他份额相应略升。
- 为什么：stairs_v1 踏面（17.4 / 18.8 cm）比 RP1 脚底（23 cm）短，参考里脚底只有中位 72% 在台阶上；用户决定不改地形、只降权重。Stage 1 m30000 上楼全失败。
- 构建：`build_v16.sh`，README + `.tar.zst`（60 MB）。

### v15（12-02，定稿）
- = v14 去掉 5 段 LAFAN：`walk2_subject3_seg14/15`、`walk3_subject3_seg15/16/17`（跪地 / 爬行 / 深蹲走，膝和小腿 66–100% 的帧陷进地面 5–13 cm）。LAFAN 保持 22.7%。
- 为什么：用户看了参考穿模视频（本地 `datasets/training_mix/amassstairs_v14/`，扫描结果 `pen_scan_v14.txt`）后决定。
- 构建：`build_v15.sh`，README + `.tar.zst`（NAS 也有）。

### v14（12-02，定稿）
- = v13 把 `ladder_v2`（43 段）换成 `ladder_v5`（28 段，v10 流水线：站定后台阶式上梯、程序化上平台，20–30°），梯子保持 15.2%（每段 40 × 4.992424 / 28）。留出 take 用 `--take-rename "^ladder_lean=ladder_stair_lean"` 沿用。
- 为什么：新梯子数据定稿。fix_start_glitch 0 失败，check_tile_fit 通过。
- 构建：`build_v14.sh`，README + `.tar.zst`（NAS 也有）。

### v13（12-01，定稿）
- = v11 把 `stepstones_v7` 换成 `stepstones_v10`（同 37 段动作，地形改成坑 + 石头加大到两只脚、间距 ≥ 0.20 m）。
- 为什么：原地形石头只高出地面 5–12 cm，踩石头旁边的地面也算成功；石头比 RP1 一只脚还小。
- 注意：提交 0ccf3b0 是在过期 worktree 上做的，误把 5 个提交的改动倒退了，54b666e 补回，只保留了 MOTION_FOLDER 的改动。
- 构建：`build_v13.sh`，README + `.tar.zst`（64 MB）。用户当时说先不训练。

### v12（12-01，弃用）
- = v11 把 `stepstones_v7` 换成 `stepstones_v8`（坑，石头没加大）。等用户看视频期间被 v13 取代，没训练。

### v11（12-01，定稿）
- = v10 把 `stepstones_v4`（leg_ik_fix + 带 IK 的修帧）换成 `stepstones_v7`（原始重定向，只修帧跳变，不用 IK；37 段，每段权重 5.397215 保持 15.2%）。
- 为什么：用户决定梅花桩不用 IK 修过的动作。
- 构建：`build_v11.sh`，README + `.tar.zst`（62 MB）。

### v10（12-01，定稿）
- = v9 把 `beam_v3`（KIT 平地直走收窄到 0.10 m 梁）换成 `beam_mocap_v1`（真实梁上动捕 41 段，0.25 m 梁，每段权重 3.409460 保持 10.6%）。
- 为什么：旧平衡木数据不是梁上动作；hhtools 让 RP1 两脚横向分开 10–12 cm，放不上 0.10 m 梁。
- 构建：`build_v10.sh`，README + FIX_NOTES + `.tar.zst`（用 `tar -h`）。没放 NAS（满）。
- 本地：`datasets/training_mix/amassstairs_v10/`（只有空的 `acp_motions_..._v10/`）。

### v9（11-30，中间版）
- = v8 只留 LAFAN `walk1–4`（再删 aiming、run、fallAndGetUp、sprint、jumps、pushAndStumble、multipleActions；526 → 180 段），LAFAN 仍 22.7%。用户 11-30 决定。没单独训练，直接做成 v10。

### v8（11-30，定稿）
- = v7（全部来源修完跳帧）+ 删 LAFAN 的 `obstacles*`、`dance1*`、`dance2*`、`fight1*`、`fightAndSports1*`（887 → 526，`EXCLUDED.txt`），各来源占比同 v4。
- 为什么：失败回放发现开局 / 中途跳帧把机器人踢飞；LAFAN 用户决定不补障碍物（lafan_v5 弃用），也不要跳舞 / 打斗。
- README + FIX_NOTES。用户确认后定稿，训练到 v10。
- 本地：`datasets/training_mix/amassstairs_v8/`（只有空的 `acp_motions_..._v8/{motions,terrains}`）。

### v5 → v6 → v7（11-29，中间版，修跳帧）
- v5 = v4 + 开头去帧（stepstones_v2、parkour_v2）；v6 = v5 + EKUT 梅花桩中段修帧（stepstones_v3）；v7 = 全部来源修完（stepstones_v4、parkour_v3、box50_v2、beam_v3、amass_stairs_v3、lafan_v4），整段检查 0 报错，没剔除片段。每版都有 `_train` / `_holdout`（沿用 v3 的留出 take）和 FIX_NOTES。
- 方法、检测阈值和修前修后的回放成功率：本地 `datasets/training_mix/amassstairs_v7/REPORT.md`（原 data_fix_start；修复代码副本在其 `src/`）。KIT 梅花桩 robust 成功率 0.01 → 0.75。
- 没切 MOTION_FOLDER，最终合成 v8。
- 本地：`datasets/training_mix/amassstairs_v7/` = 原 `data_fix_start/` 的报告部分（REPORT.md、check_*.txt、data_checks_*.yaml、replay_*.md、verify_v5.md、eval_sources.yaml、src/）。REPORT.md 里提到的各来源对比视频子目录已经按场景拆走：ekut_v3 → `stepstones/stepstones_v3`，stepstones_kit_fix → `stepstones/stepstones_v4`，顶层 ss_* → `stepstones/stepstones_v2`，parkour_fix → `parkour/parkour_v3`，顶层 pko002_* → `parkour/parkour_v2`，box50_fix → `box50/box50_v2`，beam_fix → `beam/beam_v3`，amass_stairs_fix → `amass_stairs/amass_stairs_v3`，lafan_fix → `lafan/lafan_v4`。

### v4（11-29）
- = v3 把 `ladder_v1`（32 段）换成 `ladder_v2`（43 段，加梯顶平台），比例同 v3。

### v3（11-28）
- = v2 把 `lafan_v2`（52 个整 take，51 个超过 120 s）换成 `lafan_v3`（切成 887 段，最长 26.7 s），比例不变。
- 为什么：Stage 3 的 120 s 回合要放下整段（require_full_clip），否则 Stage 3 建不起来。
- 有 `_train`（1111）/ `_holdout`（196）：泛化实验（`acp_holdout_s1`，5090D-4）。

### v2（11-28）
- 片段同 v1，只改权重：比例 0.7 : 1.5 : 0.4 : 1 : 0.3 : 0.7 : 1 : 1（见上），每段平均权重 1。
- 为什么：v1 里 amass_stairs 和 LAFAN 各占 30%，梯子、跑酷等难的来源只有 4–6%。

### v1（11-28）
- = `..._lafan_ladder_beam_v2` + `amass_stairs_v2` 180 段；amass_stairs 和 LAFAN 各 30%（LAFAN 每段 3.461538，其余每段 1）。

### 更早（11-16 ~ 11-28，逐个加来源）
- `parkour_v1`（11-16）：只有 hhtools 跨箱 24 段。替代 `acp_motions_rp1_50hz`（G1 数据转 RP1，弃用）。
- `parkour_box50_v1`（11-27）：+ box50_v1 76 段，每段等概率（`merge_datasets` 首次使用）。
- `parkour_box50_stairs_v1`（11-27）：+ stairs_v1 34 段。
- `parkour_box50_stairs_stepstones_v1`（11-28）：+ stepstones_v1 40 段。
- `parkour_box50_stairs_stepstones_getup_v1`（11-28）：+ getup_v1 8 段（182 段）。
- `parkour_box50_stepstones_lafan_v1`（11-28 10:36，中间版，没 stairs，lafan_v1 47 段）。
- `parkour_box50_stairs_stepstones_lafan_v1`（11-28）：去掉 getup，+ lafan_v2 52 段，LAFAN 占 30%（每段 1.434066）。
- `..._lafan_ladder_v1`（11-28）：+ ladder_v1 32 段（LAFAN 仍 30%，梯子 10.9%）。
- `..._lafan_ladder_beam_v1`（11-28）：+ beam_v1 36 段。
- `..._lafan_ladder_beam_v2`（11-28）：beam_v1 → beam_v2（34 段，带上下梁行走）。

## 实验子集（`exp_*`，不是正式版本）

- `exp_v16_ladx8`：`5090D-4` / `5090D-3:/data/miku/datasets/acp/exp_v16_ladx8`（12-03 00:47–00:59，README）。v16 的梯子每段权重 ×8（梯子 59.5%），motions / terrains 是指向 v16 的软链接。用于梯子抓握 A/B（ladfix 系列）。
- `exp_v16_ladder_only`：`5090D-3`（12-03 13:44）/ `4090-9`（19:01）`:/data/miku/datasets/acp/exp_v16_ladder_only`（`SUBSET.txt`：从 v16 用正则 `ladder` 取 28 段，软链接）。`subset_dataset.py`（de12c09），用于只练梯子的 ACP vs PPO（ladonly_acp / ladonly_ppo）。本地 `datasets/training_mix/exp_v16_ladder_only/` 是空目录。
