# lafan：LAFAN1 平地动作

源：Hugging Face `any4hdmi-rp1-lafan-24dof`（IBFM_ACP 的 `rp1_lafan_24dof`，`~/IBFM_ACP/humanoidverse/data/acp/any4hdmi-rp1-lafan-24dof`）：77 个 LAFAN1 take 用 GMR 重定向到 RP1 24 DoF，50 Hz，和 `assets/acp_rp1` 运动学一致。地形统一一块平地 `lafan_flat`。
工作目录 `5090D-3:/data/miku/datasets/acp_rp1_work/lafan`，脚本 `~/acp_rp1_scratch/lafan/build_lafan_rp1.sh`。训练格式 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_lafan_<版本>`。
**注意**：v8 / v9 / v15 对 LAFAN 的删减是在合并集里用 `merge_datasets --exclude` 做的，lafan 本身没有出新版本（见 training_mix.md 和各合并集的 `EXCLUDED.txt`）。
本地预览：`datasets/lafan/<版本>/`。
另有 Unitree 官方的 G1 重定向版 `miku_lafan_g1`（原始 CSV，不是训练格式），见下面第一节。

---

## miku_lafan_g1（Unitree 官方 LAFAN1 → G1，12-07 搬进数据库 miku_lib）

- 云端：`5090D-17:/data/miku/miku_lib/miku_lafan_g1/`：`meta.json`（29 个关节名、40 个 clip 名）、`raw/g1/<clip>.csv`（每行根位置 3 + 根四元数 xyzw 4 + 29 关节，30 fps）、`renders/`（40 个 mp4 + `index.csv` + `render.log`）。
- 来源：Unitree 公开的 LAFAN1 G1 29 DoF 重定向 CSV，40 条（dance、fallAndGetUp、fight、jumps、run、sprint、walk），共约 147 分钟。渲染用 `5090D-17:/data/miku/tools/render_lafan_g1.py`（mjlab `unitree_g1/g1.xml` 运动学回放，相机跟骨盆），12-07 下午渲完 40/40。
- 12-07 改动只换位置并改名，内容不变：数据原在 `5090D-17:/data/miku/datasets/lafan1_g1_unitree/`，渲染原在 `5090D-17:/data/miku/renders/lafan1_g1/`，都移进 `miku_lafan_g1`。数据的旧路径留了软链（同一天 datasets 按项目分目录后在 `datasets/instinctmj/lafan1_g1_unitree`），`/data/miku/renders` 整个删掉了（以后渲染直接放数据集目录的 `renders/`）。搬前搬后数据 41 个文件、视频 40 个，数量一致。
- 状态：原始数据，没有转成 ACP 训练格式，没进任何训练集。

## lafan_v5（LAFAN 补障碍物）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_lafan_v5`（FIX_NOTES、`obstacles.yaml`、`obstacles_takes/`）；复现脚本 `5090D-4:/data/miku/work/lafanobst/final/run_final.sh`（5090D-17 上的 `work/lafanobst` 12-07 已删）。
- 日期：11-29 16:59。
- 生成：`lafan_obstacles infer / build / check`（4343d27、462f397、c964a4d，渲染 5d7ae7b）：从 RP1 动作反推 obstacle take 里的箱子（112 段换成带箱子的地形，共 209 个长方体）。
- 为什么：终止分析发现 109 段 LAFAN 参考人悬在空中（原本有障碍物，数据里没有），成功率只有 3%。
- 状态：**弃用**（11-30 用户决定 LAFAN 不补障碍物，改成直接删掉 obstacles 类 take）。还有 8 段没还原好。
- 用在：无。

## lafan_v4（当前训练用）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_lafan_v4`（FIX_NOTES、`repair.yaml`）。
- 日期：11-29 15:33。
- 生成：`repair_glitch_frames repair lafan_v3 --select-failing --no-ease --joint-spike 30`（ecfbc63）。
- 相对 v3：只修整段检查失败的 6 段 `lafan_obstacles5_subject3_seg{09,11,13,14,16,18}`（骨盆单帧尖峰最大 2.3 m/s、脚 8.1 m/s）；其余是链到 v3 的软链接。
- 规模：887 段（合并集里再按 take 删减：v8 526、v9–v14 180、v15 起 175）。
- 状态：随合并集 v8 定稿（11-30）。
- 用在：v7–v20。
- 本地预览：`datasets/lafan/lafan_v4/`（原 data_fix_start/lafan_fix，6 段修前修后对比 + index.md）。

合并集里的删减（都保持 LAFAN 总权重不变）：
- v8（11-30 用户决定）：删 `obstacles*`、`dance1*`、`dance2*`、`fight1*`、`fightAndSports1*`，887 → 526。
- v9 / v10（11-30）：只留 `walk1–4`，526 → 180（还删 aiming、run、fallAndGetUp、sprint、jumps、pushAndStumble、multipleActions）。
- v15（12-02）：删跪地 / 爬行 / 深蹲走的 5 段 `walk2_subject3_seg14/15`、`walk3_subject3_seg15/16/17`（膝/小腿 66–100% 的帧陷进地面 5–13 cm），180 → 175。

## lafan_v3

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_lafan_v3`（`SEGMENTS.tsv`、`split_lafan.log`，无 README）；5090D-3 有副本。
- 日期：11-28 21:18。
- 生成：`split_lafan`（1979aeb）把 lafan_v2 的 52 个整 take 切成 4.9–26.7 s 的片段（中位 13.6 s，优先 8–15 s，在双脚静止处或骨盆最慢处切；fallAndGetUp 整个摔倒-起身留在一段），每段 xy 移到 tile 中心，什么都不丢。
- 为什么：Stage 3 的 120 s 回合要放下整段（`require_full_clip`），v2 有 51 个 take 超过 120 s。
- 规模：887 段，181+13 min。
- 用在：amassstairs_v3–v6。

## lafan_v2

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_lafan_v2`（README、`report.json`）；5090D-3 有副本。
- 日期：11-28 15:22。
- 相对 v1：+5 个 fallAndGetUp take（`lift_core` 抬底座 + `leg_ik_fix`；fallAndGetUp1_subject5 修完仍 -22 cm 剔除）。MOTION_FOLDER 3f23f5b。
- 规模：52 个整 take，194.2 min。
- 用在：..._lafan_v1、..._lafan_ladder_v1、..._ladder_beam_v1/v2、amassstairs_v1/v2。

## lafan_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_lafan_v1`（README、`report.json`）；5090D-3 有副本。
- 日期：11-27（目录 11-28 10:36）。
- 生成：`lafan_to_acp.py`（整 take 不切，关节重排到 ACP RP1 名字，xy 居中，根高按支撑脚定）+ `label_contacts`，不做 leg_ik_fix。
- 剔除（用户 11-27）：躺倒 / 摔倒类 13 个（fallAndGetUp*、ground*、pushAndFall*）；17 个 > 5% 的帧低于 -5 cm 的 take（在真实障碍物上录的 obstacles、爬行、摔倒段）。
- 规模：47 take，544160 帧 / 181 min。
- 用在：parkour_box50_stepstones_lafan_v1（没当过 MOTION_FOLDER）。
