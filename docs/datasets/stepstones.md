# stepstones：梅花桩（AMASS KIT / EKUT stepping stones）

人类动捕：AMASS SMPL-X `KIT/{3,424,513}/step_stones*`（27 条）+ `EKUT/{234,265}/SS1D*、SS2D*`（21 条），共 48 条。
原件在 luohy 的 AMASS 副本（只读）`/mnt/NAS-H/luohy/10_datasets/AMASS/extracted/smplx/gender-specific-20260922-full/`（Pro6000D 可读）；
工作副本 `5090D-3:/data/miku/datasets/amass_stepstones`（SMPL-X 版标的 120 fps 实际是 100 fps，副本已改成 100）。
训练格式目录都在 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_<版本>`（下文简写 `stepstones_<版本>`），每版目录里有 README 或 FIX_NOTES。
本地预览：`datasets/stepstones/<版本>/`。

版本链：raw_retarget → v1（leg_ik_fix）→ v2 → v3 → v4（修跳帧）→ v5（坑，没用）
　　　　raw_retarget → despike_noik → v6 → v7（只修跳帧，不用 IK）→ v8（坑）→ v9 / v10（加大石头）→ v11（长方形 ×1.2）/ v13（浅坑）

---

## stepstones_v13（当前训练用）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v13`（没有 README，参数在 `stepstones_shallow_pit.yaml`）。
- 日期：12-03 13:38。
- 生成：`stepstones_shallow_pit --data stepstones_v10 --depth 0.15`（82988b3），worktree `5090D-4:/data/miku/work/InstinctMJ-shallow`（代码 = efd9202，5090D-17 上的副本 12-07 已删）。
- 相对 v10：动作不动，**坑底从平台顶面下 1.5 m 抬到 0.15 m**，平台和石头柱改成立在新坑底上，平面范围和顶面不变。石头比新坑底高 0.17–0.28 m，参考动作离新坑底 ≥ 0.134 m。
- 为什么：用户要求"训练数据里的梅花桩改为浅坑"；梅花桩成功率最低，多是踩空掉进 1.5 m 深坑直接终止。Stage 3 的程序地形 double_stones 等仍是 1.5 m 坑（goal_terrains.PIT_DEPTH），没改。
- 规模：37 段，同 v10。
- 状态：**未定稿**（没写 README、没打包、没渲染视频——当时 5090D-4 没空卡）。
- 用在：v18、v19、v20。
- 本地预览：无。

## （v12：不明）

云端没有 `stepstones_v12`。推测是 12-03 的前后加长版（`stepstones_foreaft.py`，907eac2，每次落脚前后余量 ≥ 15 cm），用户否决，候选数据和地形图都已删除（原因：EKUT 很多石头一行排开、间隔约一步，两边各留 15 cm 放不下，19–38% 的落脚达不到）。不要再做这一版。

## stepstones_v11

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v11`（README；motions 是链到 v10 的软链接）；5090D-3 同名目录是解开软链接的副本。视频 `5090D-3:/data/miku/runs/stepstones_rp1/videos_rect_v11/`。
- 日期：12-02 19:35。
- 生成：`stepstones_rect --data stepstones_v10`（c047072，`--scale 1.2 --gap 0.20 --pen 0.005 --clear 0.02`）。
- 相对 v10：① v10 有 8 块石头是几个互相接触的盒子拼成的（拟合留下的窄条，多数低 5–8 cm，俯视呈 L/T/台阶形），合并成外接长方形、取有人踩那块的高度；② 每块面积 ×1.2（被挡住的方向在另一方向补长），间距仍 ≥ 0.20 m；③ mj_geomDistance 防穿模，额外穿模 ≤ 0.5 cm，只切过 2 块。280 个盒子 → 271 块长方形石头。
- 为什么：用户要求"所有桩都是长方形、面积只能扩大，再扩大约 1.2 倍"。
- 规模：37 段。
- 状态：**未定稿**（等用户看视频；没打包；没进任何合并集）。
- 用在：无。
- 本地预览：`datasets/stepstones/stepstones_v11/`（视频、`layout_v10_vs_v11.png`、`data_checks.yaml`；另有空的 `acp_motions_rp1_stepstones_v11/`）。

## stepstones_v10

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v10` + `.tar.zst`（README）。视频 `5090D-4:/data/miku/runs/stepstones_rp1/videos_grow_v10/`。
- 日期：12-01 18:10。
- 生成：`stepstones_grow --data stepstones_v8`（1659ab8，gap 0.20 m）。
- 相对 v9：石头间隙从 5 cm 改为 ≥ 0.20 m（在两块原石头中间切开），允许脚尖/脚跟像原石头一样伸出边缘，短边不够就加长另一边保两只脚面积。到最近石头的边距中位 KIT 0.21 / EKUT 0.20 m（v9 0.19 / 0.11）；97% 有人踩的石头 ≥ 两只脚面积；EKUT 有 40 块前后长 < 一只脚长（用加宽补面积）。
- 为什么：用户看 v9 觉得石头"太密"。只把 gap 调成 0.10/0.15 几乎没变化，因为当时不允许切进脚的范围。
- 规模：37 段，13811 帧 / 4.6 min（动作与 v7/v8 逐字节相同）。
- 状态：**定稿**（12-01，用户看过视频确认）。
- 用在：v13、v14、v15、v16、v17（v18 起换成 v13）。
- 本地预览：`datasets/stepstones/stepstones_v10/`（视频；另有空的 `acp_motions_rp1_stepstones_v10/`）。

## stepstones_v9

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v9`（README）。视频 `5090D-4:/data/miku/runs/stepstones_rp1/videos_grow_v9/`。
- 日期：12-01 14:11。
- 生成：`stepstones_grow --data stepstones_v8`（2d71615，默认 x 0.25、y 0.18、gap 0.05）。
- 相对 v8：每块石头加大到至少 0.25 × 0.18 m、面积 ≥ 两只 RP1 脚（0.037 m²），石头间隙 ≥ 5 cm，逐帧检查参考动作穿模再切边。有人踩的石头 100% ≥ 两只脚面积；无支撑接触帧 0（v8 每段最多 13 帧）。
- 为什么：用户要求"每个桩至少 2 个脚的面积"（原石头中位 0.20 × 0.08 m，没有一块够两只脚）。
- 规模：37 段。
- 状态：**弃用**（用户嫌太密，EKUT 间距中位只有 0.11 m，10% 相接）→ v10。
- 用在：无。
- 本地预览：`datasets/stepstones/stepstones_v9/`（视频；另有空的 `acp_motions_rp1_stepstones_v9/`）。

## stepstones_v8

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v8`（README）。视频 `5090D-4:/data/miku/runs/stepstones_rp1/videos_pit_v8/`。
- 日期：12-01 13:40。
- 生成：`stepstones_pit --data stepstones_v7`（f161dbc；README 记录的 commit 是 575cc38，默认参数）。
- 相对 v7：动作不动，地形改成坑：起点/终点平台（顶面 = 原地面），中间 1.5 m 深坑，每块石头从坑底立成柱子，石顶高度不变。37 段全保留，5 段多出 1–5 个无支撑接触帧（脚尖/脚跟伸出边缘）。
- 为什么：用户要求"石头之间是坑"，和平衡木一样——原来石头只高出地面 5–12 cm，策略踩在石头旁边的地面上也不触发终止，算成功。
- 规模：37 段，13811 帧 / 4.6 min。
- 状态：**弃用**（v12 用了它，没训练；之后改成加大石头）。
- 用在：v12（弃用）。
- 本地预览：`datasets/stepstones/stepstones_v8/`（视频；另有空的 `acp_motions_rp1_stepstones_v8/`）。

## stepstones_v7

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v7` + `.tar.zst`（README）；5090D-3 有副本。
- 日期：12-01 01:16。
- 生成：`repair_glitch_frames repair stepstones_v6 --select-flagged --no-ik --no-ease`（0c71751）：只处理整段检查有标记的 16 段，每段改 2–6 帧（Hermite 插值，不钉脚、不用 IK），ss_ekut265_ss1d105 末尾裁 3 帧；其余 21 段是链到 v6 的软链接。
- 相对 v4（上一个训练用版本）：**动作换成原始 hhtools 重定向，完全不做 IK 修复，只插值修帧跳变**；地形沿用 v4（= v1）。片段 = v4 的 40 段去掉 ss_kit3_step_stones06、ss_kit3_step_stones10、ss_ekut265_ss2d103。
- 为什么：用户决定（12-01）不用 IK 修过的版本（leg_ik_fix 和带 IK 的跳帧修复会改动作），只修跳帧；看完 despike_noik 视频后剔除关节一帧转动过大的段。
- 规模：37 段，13811 帧 / 4.6 min，最长 10.5 s。
- 状态：**定稿**（12-01）。
- 用在：v11。
- 本地预览：无视频（看 `despike_noik/`）；`datasets/stepstones/stepstones_v7/acp_motions_rp1_stepstones_v7/` 是空目录。

## stepstones_v6

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v6`（README、`provenance/`）；5090D-3 有副本，工作目录 `5090D-3:/data/miku/datasets/acp_rp1_work/stepstones_v6`。
- 日期：12-01 01:16。
- 生成：despike_noik（见下）→ `stepstones_raw_to_acp`（01b9f9e）：绕 z 转 -yaw、100 → 50 Hz 隔帧取，地形直接用 v4 的 geoms（用户要求不重新拟合）→ `r2r_to_acp` + `label_contacts --robot rp1`。
- 相对 v4：同 v7（v7 只是在它上面再修 50 Hz 的小尖峰）。
- 状态：**中间版本**（v7 有软链接指向它，不能删）。
- 用在：无（v7 用）。

## despike_noik（v6 的上游，不是训练格式）

- 云端：`5090D-3:/data/miku/runs/stepstones_rp1/despike_noik/`（42 条，100 Hz，`repair.yaml`），视频 `stepstones_rp1/videos_despike_noik/`。
- 日期：12-01。
- 生成：`despike_raw.py`（`~/acp_rp1_scratch/stepstones/`）：spike() 检测 + Hermite 插值，首尾单侧检查裁帧，关节一帧 > 10° 的整条剔除（只有 KIT/3/step_stones06），开头裁到第一步 ≤ 3°/帧。
- 为什么：用户要求"只修跳变、不用 IK"。看完视频后用户又按名单剔除中段 6–8°/帧的 5 条（KIT/424/step_stones04/06/07、KIT/3/step_stones10、EKUT/265/SS2D103），并让 v1 当年剔除的 5 条也剔除，最终 37 条进 v6。不要把 DROP_DEG 降到 5 代替名单（会误删开头有沉降的片段）。
- 本地预览：`datasets/stepstones/despike_noik/`（42 条视频 + `clips.txt`）。

## stepstones_resize（11-30 实验，未成版本）

- 云端：`5090D-3:/data/miku/datasets/acp_rp1_work/stepstones_resize/`（`fixed/` 下有 metadata、`stepstones_resize.yaml`）。
- 日期：11-30 22:37–23:27。
- 内容：从 v4 出发，石头目标放大到 2 只脚长 × 3 只脚宽（0.46 × 0.24 m），再 IK 修动作（`ik_*`、`ikr_*`、`joint_clamp.yaml`）。
- 状态：**弃用**（没有转成正式版本；之后改走"原始重定向 + 坑 + 加大石头"路线）。生成脚本不明。
- 本地预览：`datasets/stepstones/stepstones_resize/layout.png`。

## stepstones_v5

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v5`（只有 `stepstones_pit.yaml`，无 README）；5090D-3 有副本。
- 日期：11-30 18:30。
- 生成：`stepstones_pit --data stepstones_v4`（早期版本，f161dbc 前后）。
- 相对 v4：同 v8 的坑地形，但基于 IK 修过的 v4；4 段因为参考脚在坑上方站地太久被剔除，剩 36 / 40 段。
- 状态：**弃用**（没用过；后来动作换成 v7）。
- 本地预览：`datasets/stepstones/stepstones_v5/`（视频、`data_checks.yaml`、`stepstones_pit.yaml`）。

## stepstones_v4

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v4`（FIX_NOTES）；5090D-3 有副本。
- 日期：11-29 15:33。
- 生成：`repair_glitch_frames repair stepstones_v3 --select _kit --select-flagged --human <AMASS 脚踝>`（367d661）。
- 相对 v3：修 KIT 20 段：按人体脚踝静止段钉住支撑脚（腿 IK）+ 尖峰窗口 Hermite 插值 + 13 段改成从静止起步。滑动中位 0.175 → 0.035 m/s。
- 为什么：KIT 段也有 hhtools 重定向的单帧乱跳和支撑脚瞬移。
- 规模：40 段。
- 状态：FIX_NOTES 写"未定稿"，但作为 v8 的一部分 11-30 随 v8 一起定稿。
- 用在：v7、v8、v9、v10（v11 起换成 v7）。
- 本地预览：`datasets/stepstones/stepstones_v4/`（原 data_fix_start/stepstones_kit_fix，修前修后对比 + index.md）。

## stepstones_v3

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v3`（FIX_NOTES）。
- 日期：11-29 14:34。
- 生成：`repair_glitch_frames repair stepstones_v2 --select _ekut --human ...`（7302477 / 867e23f）。
- 相对 v2：修 EKUT 20 段：钉住支撑脚（人体脚踝静止时 hhtools 把支撑脚挪了最多 19 cm）、插值单帧尖峰、10 段改成从静止起步。
- 状态：中间版本。用在：v6（未定稿中间集）。
- 本地预览：`datasets/stepstones/stepstones_v3/`（原 data_fix_start/ekut_v3，before/after + index.md + data_checks.yaml）。

## stepstones_v2

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v2`（FIX_NOTES、`start_fix.yaml`）。
- 日期：11-29 13:35。
- 生成：`fix_start_glitch fix stepstones_v1`（6e24600）。
- 相对 v1：40 段都从后面的帧开始（切掉 1–19 帧，中位 5）：去掉重定向 warm-up 的开头跳变。
- 为什么：失败回放发现 KIT 梅花桩第 0→1 帧骨盆跳 3 cm、关节跳 0.5 rad，reset 用第 0 帧速度，一开局就被踢飞（robust 成功率 0.01 → 去帧后 0.75）。
- 状态：中间版本。用在：v5（未定稿中间集）。
- 本地预览：`datasets/stepstones/stepstones_v2/`（`ss_*__orig.mp4` / `__fixed.mp4`，原 data_fix_start 顶层）。

## stepstones_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stepstones_v1`（README、`box_fit.txt`、`rp1_ik.json`）；5090D-3 有副本。
- 日期：11-27 20:58。
- 生成：人脚落点重建石头（`~/acp_rp1_scratch/stepstones/stones.py`）→ hhtools interaction-mesh 在石头上重定向（`retarget_terrain_all.sh`）→ `prep_stepstones_acp.py`（转正、100 → 50 Hz）→ `stl_to_box_geoms` → `r2r_to_acp` → `leg_ik_fix --limbs legs arms` → `label_contacts`。InstinctMJ 2c50320，MOTION_FOLDER 4227bb9。
- 规模：40 段，15075 帧 / 5.0 min；石顶高出地面 2–16 cm，每段 6–13 个盒子。看视频后剔除 8 段（用户 11-27）。
- 状态：**定稿**（11-27 用户看视频确认）。
- 用在：parkour_box50_stairs_stepstones_v1 起所有早期合并集，到 amassstairs_v4；v5–v7 换成 v2/v3/v4。
- 本地预览：无（v1 当年的视频 `5090D-3:/data/miku/runs/stepstones_rp1/videos_dataset_v1/`）。

## raw_retarget（原始重定向，所有版本的源头）

- 云端：`5090D-3:/data/miku/runs/stepstones_rp1/terrain/<KIT|EKUT>/<subj>/<stem>/<stem>/<stem>.csv`（100 Hz，48 条，28 DoF，11-27 生成后没改过）+ `<stem>_terrain.obj` + `source_stones.json`；源骨架 `src_joints/`；视频 `videos_raw_retarget/`。
- 已知坑：hhtools 的 `_enforce_mapped_ankle_laterality` 在两脚横向间距 < 8 cm 时把脚踝目标改成"中点 ± 4 cm"，梅花桩上反复开关，造成单帧跳约 5 cm（跳帧的根因，11-30 查明）；rp1 的脚粘地从未生效。
- 本地预览：`datasets/stepstones/raw_retarget/`（48 条视频 + `clips.txt`）。
