# ladder：爬梯

**两套编号别搞混**：流水线工作目录的版本号（`acp_rp1_work/ladder/ladder_<组>_v5 … v10`）和训练格式的版本号（`acp_motions_rp1_ladder_v1 … v5`）不是一回事。对照：

| 训练格式 | 流水线版本 | 成品（每组） | 状态 |
|---|---|---|---|
| ladder_v1 | v4 | `rp1_ladder_lean{20,25,30,35}` | 定稿，旧 |
| ladder_v2 | v5 | `rp1_ladder_top_<组>` | 定稿，训练集 v4–v13 用 |
| ladder_v3（5090D-4） | v6 | `rp1_ladder_top_<组>_v2` | 未定稿 |
| ladder_v4 | v7 | `rp1_ladder_top_<组>_v3` | 未定稿 |
| （没有） | v8（DH116S 手）、mountfix1、v9 | 只有工作目录 | 未转训练格式 |
| **ladder_v5** | **v10** | `rp1_ladder_stair_<组>` | **定稿，训练集 v14 起用** |
| ladder_mixamo_v1 | —（Mixamo _fix 集） | — | 未定稿，只进了 v17 |

12-07 起 5090D-17 上只留 `rp1_ladder_stair_<组>`（v10）的每组成品；`rp1_ladder_lean*`、`rp1_ladder_top_*`（含 `_v2`/`_v3`）和工作目录 `acp_rp1_work/ladder/` 已删除，各版本的训练格式 `acp/acp_motions_rp1_ladder_v*` 还在。soma 库移到了 `miku_lib/raw_datasets/boneseed_soma_rp1_50hz/`。

12-07 晚上新布局：这 4 组成品（lean20 / lean25 / lean30 / lean25_s08，各带 README + `.tar.zst`）是 ladder_v5 的构建输入（`ladder_to_train.py` 变换前、梯子自己坐标系下的版本，和 v5 的文件内容不同），现在只放在 `5090D-17:/data/miku/runs/instinctmj/retarget/ladder/`；`datasets/instinctmj/` 顶层那份用户要求删掉了（删前逐文件和压缩包比对一致）。ladder_v5 本身在 `datasets/instinctmj/parts/rp1/ladder/v5`。

**重名坑**：`5090D-3:/data/miku/datasets/acp/acp_motions_rp1_ladder_v3`（12-01，14 段 mxl_*，Mixamo _fix 集）和 5090D-4 的 ladder_v3（v6，43 段）不是同一个数据；前者在 5090D-4 上改名为 ladder_mixamo_v1。

梯子流水线的数据源：BONES-SEED soma_uniform（GMR 重定向到 RP1 的库 `5090D-4:/data/miku/datasets/rp1_soma_uniform_seed_nomirror_50hz`，`230323/ladder_climbing_up_start_*`，上平台参考是倒放的 `down_start_{over,through}_*`，行走 `220713/walk_forward_stop_003__A024`）。脚本 `src/instinct_mj/scripts/acp/ladder/`（README.md）；工作目录 `5090D-4:/data/miku/datasets/acp_rp1_work/ladder/`，QA 统计 `qa_v6 … qa_v10`，渲染 `render_v5 … render_v10`。组名 `lean20/25/30/35/40` = 梯子约 69/65/60/55/50°，`_s08` = 横杆间距 ×0.8。
本地预览：`datasets/ladder/<版本>/`。

---

## ladder_mixamo_v1（Mixamo 爬梯 _fix 集）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_ladder_mixamo_v1`（README、`build_v17.sh`、`glitch_check.yaml`）。原始 _fix 集 `5090D-4:/data/miku/datasets/raw/rp1_ladder_mixamo_v1_fix` = `5090D-3:/data/miku/datasets/raw/rp1_ladder_mixamo_v1_fix`（11-30 15:49，sha256 一致，用户提供；RP1 28 DoF 机器人空间 + terrain.json，已过 QA、做过悬空修正）。
- 日期：12-03 13:08（5090D-3 上的同源 ladder_v3 是 12-01 15:21，32d007f）。
- 生成：`mixamo_ladder_raw_to_acp`（28 → 24 DoF，只留腕 roll）+ `label_contacts --robot rp1`，InstinctMJ 4cfa351（worktree `InstinctMJ-v17`，12-07 已删）；mxl_* 改名 ladder_mixamo_*，group `ladder_mixamo`。
- 相对 ladder_v5：完全不同的来源——7 个 Mixamo 动作 + 镜像（倾斜单/双段、竖直中段/到顶），横杆是方盒、立柱是倾斜方盒；**没有走近梯子和上平台**。
- 为什么：用户要求用桌面上的 `rp1_ladder_mixamo_v1_fix` 替换 Stage 1 的梯子数据，新做一版，旧版保留。
- 规模：14 段，2720 帧 / 54.4 s，50 Hz。
- 已知问题：14 段全部过不了 `fix_start_glitch check` 的 body 检查：约每 11 帧一次单帧速度跳变，骨盆尖峰 incl_one 1.1、incl_two 3.6–3.8、vert_* 5.7–6.1 m/s。
- 状态：**未定稿**（等用户决定平滑后重做还是直接用；MOTION_FOLDER 没切过去）。
- 用在：v17（没训练）。
- 本地预览：`datasets/ladder/ladder_mixamo_v1/`（`render_preview/`、`rp1_ladder_mixamo_v1_fix/`，目前是空目录）。

## ladder_v5（流水线 v10，当前训练用）

- 云端：训练格式 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_ladder_v5` + `.tar.zst`（README、`make_ladder_v5.sh`、`tile_fit.json`）；每组成品 `5090D-4:/data/miku/datasets/rp1_ladder_stair_{lean20,lean25,lean30,lean25_s08}`（各有 README + `.tar.zst`）；压缩包也在 4090-B NAS `/mnt/nas/miku/datasets/`。lean35 / lean35_s08 / lean40 的 v10 数据保留在 `acp_rp1_work/ladder/ladder_<组>_v10`。
- 日期：12-02 10:40（流水线 v10 是 12-02 凌晨到 09:30）。
- 生成：v9 + `top_stair.py`（`build_group.sh TOP=stair`，5428d1f）；定稿脚本 `make_ladder_v5.sh` / `readme_stair.py`（9826c20）；构建包装 `5090D-4:~/acp_rp1_scratch/ladder_mount/run_all10.sh`。
- 相对 ladder_v2（上一个训练用版本），经过 v6–v10 的累计变化：
  - 上梯：v2 是"一只脚先上杆 → 双手抓 → 另一只脚离地"，RP1 单脚站立质心偏 16 cm、逆动力学只有 23% 的帧撑得住。现在是**走到梯前站定、双手先抓、重心侧移、领先脚像上台阶一样一步踏上第一根横档**（v9 `mount_stair.py`），第一根横档在 0.15–0.22 m（v7 起）。
  - 爬梯阶段至少一只手在梯子上（v6/v7；v2 里 21.9% 的帧双手都不在梯子上）。
  - 上平台：v2 是 soma 下梯片段倒放 + 绕平台边缘从倾斜转回竖直（骨盆被拖 27–61 cm、躯干前倾 63–76°、平台离梯子远、手撑在空中）；现在是**程序化上平台**：平台顶 = 再高一根横档的台阶，双手沿立柱上移，一只脚踏上平台、松同侧手，另一只脚跟上、站直，往前一步。转身 ≤ 17°、躯干前倾 18–50°。
  - 手用训练时的腕胶囊（不带 DH116S 手）。
- 为什么：用户 12-01 看了 ladder_v2 的渲染：平台离梯子太远、没有横档时手撑在空中、上梯"飘过去"；Stage 1 上不了梯子的诊断（一脚先上杆在 RP1 上几乎做不到）。用户要求不收 35° / 40° 组（但不删）。
- 规模：28 段，30096 帧 / 601.9 s：lean20 6、lean25 8、lean30 8、lean25_s08 6。
- 状态：**定稿**（12-02，用户确认）。
- 用在：v14、v15、v16、v18、v19、v20（v17 换成 mixamo）。
- 本地预览：`datasets/ladder/ladder_v5/`（原 ladder_v10：`index.md`，`compare/` 是 v9 vs v10，`single/` 是 v10 全部 41 段——含未收录的 lean35/40——和 `single.zip`）。

## 流水线 v9（未转训练格式）

- 云端：`5090D-4:/data/miku/datasets/acp_rp1_work/ladder/ladder_<组>_v9`，QA `qa_v9`，渲染 `render_v9`；worktree `5090D-4:/data/miku/work/InstinctMJ-ladder9`（代码 = 34e30ae，5090D-17 上的副本 12-07 已删）。
- 日期：12-02 01:32–01:37。
- 生成：复用 v7 的 ext，`build_group.sh EXT_FROM=… MOUNT=stair TOP_ARGS="--edge 0.10 --plat-shift 0.10"`（cdf7b48、5689caa），`HANDS=capsule`。
- 相对 v7：上梯改成站定后台阶式一步踏上第一根横档（`mount_stair.py`）；平台前沿 0.15 → 0.10 m，上平台参考整体向梯子挪 0.10 m；站定时手臂自然下垂。去掉 5 段第二只脚很早离地、合成不出来的。
- 规模：44 段。
- 状态：**中间版本**（被 v10 取代）。
- 本地预览：`datasets/ladder/ladder_work_v9/`（`index.md`，`compare/` v7 vs v9，`single/`）。

## mountfix1 / v8（只有工作目录）

- mountfix1：`5090D-4:acp_rp1_work/ladder/ladder_<组>_mountfix1*`（12-01 22:12–22:23），另一个会话改 mount_synth，脚本没提交。状态：弃用 / 不明。
- v8（DH116S 五指手版）：`ladder_<组>_v8`（11-29 17:06，7 个组都有目录；是否每组都跑完不明），握持中心离腕约 0.27 m，按 `acp_rp1_work/ladder/grip_spec_dh116s.yaml` 重做（879b69d、76d1d83、7e2e78e）。用户后来决定训练机器人不带手，**弃用**。`acp_motions_rp1_ladder_v5` 这个名字当时预留给它但没生成过。

## ladder_lean25_nowalk_depen（诊断）

- 云端：`5090D-4:/data/miku/datasets/acp_rp1_work/ladder/ladder_lean25_nowalk_depen`（12-01 18:28，metadata + motions + terrains + render）。
- 内容：lean25 组 9 段，不接行走、跑过 depen 的版本。用途推测是看上梯/去穿模的诊断，具体生成命令**不明**。
- 本地预览：`datasets/ladder/ladder_lean25_nowalk_depen/`。

## ladder_v4（流水线 v7）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_ladder_v4`（FIX_NOTES）；每组 `rp1_ladder_top_<组>_v3`；工作目录 `ladder_<组>_v7`，QA `qa_v7`，渲染 `render_fix_v7`。
- 日期：11-29 16:09。
- 生成：ede5b77、4324d3a、0b7ddec、e34c2d6，`VER=v7 make_ladder_v3.sh`。
- 相对 v3：用户澄清"至少一只手在梯子上"只管爬梯本身，上梯和上平台保留原动作；重新拟合梯子，第一根横杆降到 0.19 m（0.15–0.22）；抓在被平台删掉的横杆上的手改抓同高度的立柱；换手重叠 5 帧。
- 规模：43 段（同 v2 的 clip）。
- 遗留：上梯阶段软限位、腿和横杆间隙、个别段髋 yaw、5 处跳帧没解决；上梯"飘"（源动作带 ~1 m/s 走进梯子、一步 0.6 m 甩上横档）。
- 状态：**未定稿**（被 v9/v10 取代）。
- 用在：无。
- 本地预览：`datasets/ladder/ladder_v4/`（原 ladder_fix_v7：v3 vs v4 的 full / mount 对比 + index.md）。

## ladder_v3（流水线 v6，5090D-4）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_ladder_v3`（FIX_NOTES）；每组 `rp1_ladder_top_<组>_v2`；工作目录 `ladder_<组>_v6`，QA `qa_v6`，渲染 `render_fix_v6`。
- 日期：11-29 14:54。
- 生成：746d08b..eb30600（f57cddb），`build_group.sh`（VER=v6，MOUNT=source）+ `make_ladder_v3.sh`。
- 相对 v2：用户改要求"先抓手、再迈脚"，抬脚前移重心、腿和横杆至少 5 cm 间隙、关节在 0.9 倍软限位内、任何时刻至少一只手在梯子上、修脚踩横杆的穿模。双手离梯帧 21.9% → 0.7%，legal-start 39–59% → 81–84%。
- 遗留：手只能推、第一根横杆仍在膝盖高度、上梯软限位超限。
- 状态：**未定稿**。用在：无。本地预览：无（视频曾在本地 videos/ladder_fix_v6，已不在）。

## ladder_v2（流水线 v5）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_ladder_v2` + `.tar.zst`（README、SOURCES.txt）；每组 `5090D-4:/data/miku/datasets/rp1_ladder_top_{lean20,25,30,35,40,lean25_s08,lean35_s08}`（各有 README + `.tar.zst`）。
- 日期：11-29 13:22。
- 生成：`build_group.sh` 在 extend_climb 后加 `top_synth.py`（倒放 soma down_start_over/through 翻上平台），显式迈步路径 + 整段轨迹 IK，depen 加速度重解 pass；cfb78f3 / 0b104fc / 9ee7bcc；`ladder_to_train.py` + `merge_datasets`。
- 相对 v1：**加了梯顶平台**（高 2.1–4.1 m、深 1.6 m、宽 2.0 m），爬完跨上平台站直；多了 lean40 和两个 0.8 倍横杆间距组；上平台平滑化（骨盆峰速 ≤ 1.3 m/s，平均 jerk 17–35，原来 210–450）；脚落平台陷入 3–5 cm 修到 ≤ 0.5 cm。
- 为什么：用户要求爬梯以上平台结束，并嫌上平台不平滑。
- 规模：43 段，35730 帧 / 714.6 s（行走 24%、上梯 9%、爬梯 52%、上平台 15%）：9/8/8/7/5/4/2 段。
- 状态：**定稿**（11-29）。
- 用在：v4–v13（以及 v5–v12 中间集）。
- 本地预览：`datasets/ladder/ladder_v2/`（原 ladder_train_v11：5090D-3 `acp_rp1_work/ladder/render_train_v11`，从训练集 v11 里渲染的 ladder_top_* 片段，12-01）。

## ladder_v1（流水线 v4）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_ladder_v1`（README、SOURCES.txt）；5090D-3 有副本；每组 `5090D-4:/data/miku/datasets/rp1_ladder_lean{20,25,30,35}` + `.tar.zst`。
- 日期：11-28 15:18（每组成品 15:15）。
- 生成：`rp1_ladder_fit` → `rp1_ladder_pin` → `extend_climb --rungs 6` → `mount_synth`（一只脚先上杆，用户当时要求的顺序）→ `prepend_walk` → `fix_rails` → `depen` → `label_contacts`；c839ab5，MOTION_FOLDER 232f5c9。
- 规模：32 段，19684 帧 / 393.7 s；lean20/25/30/35 = 9/8/8/7 段。每段走约 1.5 m → 一只脚上杆 → 双手抓 → 另一只脚离地 → 爬约 10 根横杆，**没有平台**。
- 已知坑：旧 `check_pen.py` 因接触位掩码不匹配永远报 0 cm，实际膝盖/大腿穿横杆约 7 cm（之后改用 mj_geomDistance）。
- 状态：**定稿**（旧）。
- 用在：parkour_box50_stairs_stepstones_lafan_ladder_v1、..._ladder_beam_v1/v2、amassstairs_v1/v2/v3。
- 本地预览：`datasets/ladder/ladder_v1/`（原 ladder_lean_v1_rp1，lean20–35 共 32 段 × 2 个视角，12-01 渲染）。

---

## 其他来源（原始重定向，未进训练集）

### ladder_boneseed（BONES-SEED 爬梯，hhtools）
- 云端：原始 BVH `5090D-3:/data/miku/datasets/raw/boneseed_ladder_bvh_20261202`（50 段不含镜像，SHA256SUMS；原件 `H20-96-2:/mnt/INTACT-WAM-NAS/luohy/10_datasets/BONES-SEED/extracted/soma/uniform/bvh/230323/`，只读）；产物 `5090D-3:/data/miku/datasets/acp_rp1_work/ladder_boneseed/`（npz50、rp1_csv、fit/{motions,terrains,contacts,fit_summary.yaml}、render）。
- 日期：12-02 00:57–01:27。
- 生成：hhtools 重定向 + 从动作拟合梯子，**不修 IK**（用户要求）；每段整体平移 z 抵消 hhtools 第 0 帧高度锚定；9bcf747，`src/instinct_mj/scripts/acp/ladder/boneseed/README.md`。
- 内容：10 类（up_start / down_start / over / through / loop / stop / jumpdown / stepdown / idle / jump_on），梯子 80–95°（中位 88°），A300/A301 间距 0.261 / 0.294 m，4 段有平台。28 DoF，没转 24 DoF 训练格式。
- 状态：未定稿。本地预览：`datasets/ladder/ladder_boneseed/`（50 段视频 + `fit_summary.yaml`）。

### ladderbig_rp1（KIT ladder_big 折梯）
- 云端：输入 `5090D-3:/data/miku/datasets/amass_ladderbig/`（6 个软链接，指向 `amass-smplh-kit/KIT/912/912_3_{11,12,14,15,17,18}`），输出 `5090D-3:/data/miku/runs/ladderbig_rp1/{rp1,src,videos}`，脚本 `~/acp_rp1_scratch/ladderbig/`。
- 日期：12-02 00:39–00:56。
- 内容：hhtools Newton 原始重定向（预设沿用平衡木），从落脚点拟合 A 字折梯（RP1 缩小后间距约 19.5 cm，只站到第 2–3 级）；手大多在递东西/拧螺丝，没扶梯子；15 号没站上踏板。
- 状态：未定稿。本地预览：`datasets/ladder/ladderbig_rp1/`（6 段视频 + `.ladder.json`）。

### mixamo_retarget（Mixamo FBX → RP1，4090-9）
- 云端：原始 FBX `4090-9:/data/miku/datasets/raw/mixamo_ladder_fbx_20261130/`（4 个 FBX，11-30 加入；原来在仓库的 `ladder_dataset/`，提交 333228a）；产物 `4090-9:/data/miku/datasets/acp_rp1_work/ladder_mixamo/{glb,npz50,rp1_csv_*,rp1_raw_*,render*}`。另有 11-27 的旧拷贝 `5090D-4:/data/miku/datasets/raw/mixamo_ladder/`（5 个 FBX，同一批动作、哈希不同，`Climbing1` = 新的 `Climbing2`）。
- 日期：11-30。
- 生成：fbx2glb → hhtools convert → concat_loop（Start + 3×Climbing_Ladder）→ 修 GLB 标定（calib_glb_hinge）+ 髋弯（hip_bend_preset）+ 真实 rest pose（rest_prepend）→ hhtools retarget → ladder_to_acp 拟合梯子；63094ea、f856273、c3c2dda、ad09721，`src/instinct_mj/scripts/acp/ladder/mixamo/README.md`。
- 结果：loop3 是 86° 梯子、不穿模；Climbing / Climbing2 约 72°，Climbing2 髋/膝穿横杆 7.2 cm；脚接触时滑 7–24 cm；没跑 pin/depen。
- 状态：未定稿（之后用户提供了另做的 _fix 集，见 ladder_mixamo_v1）。
- 本地预览：`datasets/ladder/mixamo_retarget/`（原 ladder_mixamo_rp1：3 段视频 + 中间帧截图 + `calib/`）；原始 FBX 用户自己放在 `datasets/ladder/mixamo_fbx_raw/`。

### soma_raw（soma 爬梯原始重定向的渲染）
- 本地 `datasets/ladder/soma_raw/`（原 ladder_human_rp1_raw，12-01 17:07）：`ladder_climbing_up_start_R_004__A300`、`R_102__A301` 几个视角的视频。推测是 `rp1_soma_uniform_seed_nomirror_50hz` 里上梯片段没经流水线的原样渲染，**来源云端目录不明**。

### 其他原始数据
- CMU 爬梯：`5090D-4:/data/miku/datasets/raw/cmu_ladder/`（ASF/AMC：13_33/34、14_33/34/35、86_13、143_37）；AMASS 版 86_13、143_37 在 `5090D-3:/data/miku/datasets/amass_ladder/`。没有梯子几何，未使用。
- 官方 perceptive_humanoid_release 的 Ladder（`Ladder_rp1_28dof.tar.gz`、`Ladder_g1_29dof.tar.gz`）：`5090D-4:/data/miku/datasets/raw/perceptive_humanoid_release_data-20261121/`。未使用。
- 调研结论（12-02）：公开数据里没有专门的人类爬梯动捕；EgoHTR 只有 1 段攀爬（gated），LadderMan 只有 1 段 G1 参考。
