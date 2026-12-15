# KLT-SCAN-G1：用 S1 老师锚替代 EO75（scan 模型，从 S1 重新训练）

2026-12-16 · 状态：S1 训练中（5090D-17 GPU4，12-16 01:08 起）；S2、S3 待开始；`ACP_PLANNER_KL` 已实现（S3 goal 环境锚 S2 规划器），参考标签 BC 由默认的 command 标签提供、不另外实现

设计和每一项的推导见 `docs/plans/kl_teacher_anchor_g1.md`（下面称"设计文档"）。这里只记这次实验的思路、流程、时间和判定。

## 1. 要回答的问题

S2、S3 不再用 EO75（25 % 环境执行参考接触 + `ACP_LABEL_KEEP`），改成全部交给规划器（η → 1），用 **S1 老师锚**（跟踪器动作和冻结的 S1 比）加上**规划器的锚**保住 S1 学到的能力。这样做，S3 的最终效果能不能不差于现在的默认做法，同时把 S1 的接触跟踪（梯子、攀爬、起身时的手接触）保留下来？

只比两条线：

| | S2 | S3 |
|---|---|---|
| **A·def**（现状） | A：代码默认（EO75） | 代码默认（EO75 + LABEL_KEEP） |
| **C·anc**（新方案） | C：η → 1 + 跟踪器锚 | η → 1 + 跟踪器锚 + 规划器 KL（goal 环境） |

两条线的规划器都用 command 标签训练（参考回合的标签 = 参考接触目标），这是代码默认，不算 C 的改动。

## 2. 思路

1. **为什么要锚**：跟踪器观测里只有接触目标（27 维）在 S1 和 S2/S3 之间变。η → 1 以后跟踪器再也看不到参考接触目标，"看到参考接触就按 S1 的方式伸手、迈步"这个映射得不到梯度，会慢慢被覆盖；规划器在梯子上不给手目标时，RL 会学出不用手的方式。EO75 靠一部分环境真的执行参考目标来保，但仍然退化（旧线攀爬手接触 S1 0.72 → EO75 S2 0.36），而且 η 到不了 1。
2. **怎么锚**：在想象出来的状态上，用 detach 的观测比较学生和冻结 S1 的动作，D = ‖π − π₁‖² / A（设计文档 4.1）。
   - (a) 把接触目标换成参考目标问一次（反事实），保住"参考命令 → 动作"；
   - (b) 用实际执行的观测（规划器目标）问一次，让跟着规划器走时的动作方式也像 S1；
   - 每组一个目标 δ，λ 自适应（D > 1.5δ 翻倍、< δ/1.5 减半），不退火；S1 自己做不好的 clip 权重为 0。
3. **规划器也要锚**（设计文档第 5 节）：S3 goal 环境锚本组 S2 冻结的规划器（`ACP_PLANNER_KL`），防止 S3 的规划器把梯子上的手目标丢掉。参考标签 BC（REFBC）不另外实现：12-15 起 S2 / S3 默认用 command 标签（e1cb55f），参考回合的规划器标签就是环境给跟踪器的参考接触目标，S2 每个规划器 batch 还有 25 % 来自 S1 上 command 标签采集的预训练 replay。A 组同样有这一项，所以 A / C 在规划器上只差 S3 的 `ACP_PLANNER_KL`。
4. **为什么从 S1 重新训练**：12-15 第 0、1 步用的老师是旧线的 S2EXP-G1 S1 m50000，没有 scan 模型、没有 DC 电机，评测时得关掉 scan 开关，和现在的默认配置不一致。现在 `g1_scan_reconstract` 的默认值已经包括 scan 模型（池化 + 结构噪声 + 遮挡）、不对称接触标签（4,1 / 3,1）、v10 数据集和 DC 电机。老师、clip 权重、δ、λ₀ 都要跟着换。
5. **数据集 v10**：比 v9 多 27 条坑深梅花桩 clip（9 → 36），但 v10 把梅花桩原来的权重分给了这些 clip。S1 的 bins 先验按"权重 × 时长"取，各地形族占比两版完全相同：balance_beams 16.0 %、climbing 11.9 %、gaps 9.4 %、ground_recovery 11.9 %、ladder_climbing 15.9 %、stairs 12.5 %、stepping_stones 16.2 %、walking 6.2 %（S1 启动日志的 `[bins] clip-weight prior` 一行，和 v9 run 的同一行一致）。规划器的参考 replay 先在地形类型间均匀抽，梅花桩 clip 多了也不多占。会变的只有梅花桩内部单个 clip 的份额（约为原来的 1/4），以及 bins 按回报偏向难区间时实际比例会略偏离先验（看训练日志 `bins/p_mass/<族>`）。

## 3. 共同设置

- 机器：5090D-17，同时最多 2 张卡。
- 代码：`g1_scan_reconstract`。S1 固定在 b21b823（worktree `/data/miku/work/InstinctMJ-KLT-SCAN-G1-S1`，`logs` → `runs/instinctmj`）；S2 / S3 用 S1 结束时 `g1_scan_reconstract` 的最新提交（含 `ACP_PLANNER_KL`），另建 worktree。
- 数据集 `sets/g1_main/v10`（代码默认，脚本里显式写 `ACP_DATASET`）；seed 1；其余全部代码默认。
- 实验目录 `runs/instinctmj/exp/KLT-SCAN-G1/`；run 名 `rp1AcpTrackV1_KLT-SCAN-G1`、`rp1AcpStage2V1_KLT-SCAN-G1-{A,C}`、`rp1AcpStage3V1_KLT-SCAN-G1-{Adef,Canc}`。
- 脚本开头清掉所有 `ACP_*`，只设本组要的；启动前把每组的全部 `ACP_*` 列出来。

## 4. 流程和时间

时间按 5090D-17 的实测速度估：SCAN-G1 S1 1.24–1.30 it/s，S2 0.84–1.0 it/s（10000 次 3.3 h），S3 0.72 it/s；锚的开销 S2 / S3 约 1–2 %。

### 4.1 S1（1 张卡，约 10.6 h；没过停止规则再加约 3 h）

脚本 `/data/miku/work/klt_scan_g1_s1.sh`（判定 `/data/miku/work/klt_scan_g1_s1_rule.py`），一张卡做完下面全部：

1. 从头训到 40000，每 2000 存一次（约 8.9 h）。
2. 训练结束后对 m30000 … m40000 跑 eval_tracker（paper 模式，v10 全部 96 个 clip 从 phase 0 开始，每 clip 8 回合），按 metadata 的 `dataset` 分族（约 1 h）。
   - **停止规则**：梯子 ≥ 0.7 且攀爬 ≥ 0.6 连续两个 checkpoint 成立，取这一对的第二个为 S1_FINAL。依据是 SCAN-G1 的评测：梯子 22–28k、攀爬 28k 才学会，30k 时梯子 0.72、攀爬 0.65。
   - 30–40k 都没过：续训到 50000（约 2.2 h），再评 42k … 50k（约 50 min）；还没过就用 m50000。
   - 为什么不边训边评：S1 训练进程一个就占 31.5 GB（整张 32 GB 卡），评测放不下；另开一张卡又和第 2 张卡的开发冒烟冲突。
3. S1_FINAL 的阶段 0 老师评测（参考接触目标，每 clip 16 回合，约 20 min）→ `kl_clip_weights.py` 重新生成 `teacher_clip_w.tsv`（新增的 27 个梅花桩 clip 也有权重）。
4. 在 S1_FINAL 上采集并预训练规划器（`pretrain_planner.py collect`，command 标签；`train` 20000 步，约 35 min）→ `exp/KLT-SCAN-G1/pretrain/planner_s<k>.pt`、`replay_train.pt`。

S1 训练期间，用第 2 张卡做下面的开发和冒烟（不占训练卡）：

| 开发项 | 用在 | 内容 |
|---|---|---|
| `ACP_PLANNER_KL=on` | C·anc | 已实现（`rl/acp/planner_anchor.py`）：S3 goal 环境锚本组 S2 冻结的规划器，KL_aff + 伯努利 KL_occ，输入用 replay 里的 goal 状态；`on` = λ 1 → 0.1（从 `planner_update_start_iter` 起 5000 次），beam、stepping_stones 权重 0 |
| S2 / S3 流水线脚本 | 全部 | 每组 训练 → 评测，自动 `mexp link` |

### 4.2 S2：A、C 并行（2 张卡，约 4.6 h）

两组都从 S1_FINAL 起 10000 次（代码默认：规划器冻结到 7000，之后每 300 次 burst 200 步，command 标签，25 % 预训练 replay），`--agent.planner-checkpoint exp/KLT-SCAN-G1/pretrain/planner_s<k>.pt`，每 500 次存一次。

| 组 | 开关 |
|---|---|
| A | 代码默认（`eta_obs_max` 0.75 + `ACP_LABEL_KEEP`）；`ACP_KL_TEACHER=<S1_FINAL> ACP_KL_CLIP_W=<新表> ACP_KL_PROBE=0.05`（只记录 D，不加 loss） |
| C | `--agent.eta-obs-max 1.0`、`ACP_LABEL_KEEP=0`；`ACP_KL_TEACHER=<S1_FINAL> ACP_KL_CLIP_W=<新表> ACP_KL_PROBE=0.05 ACP_KL_REF=on ACP_KL_PLAN=on` |

- 训练约 3.4 h；m10000 评测约 1.2 h（同卡接着跑）。
- **δ、λ₀ 沿用旧线标定**（参考环境 δ = 0.20，S2 λ₀ (a) 0.67 / (b) 0.70）。A、C 并行，来不及先用新老师标定；λ 会自适应。A 训完后用 `kl_probe.py` 在 A m10000 上按设计文档第 1 步重标（手接触族 D(o_ref) 中位数的 0.5 倍、锚梯度占 10 % 的 λ₀，约 15 min）。新 δ 和 0.20 差 2 倍以上时，C 的约束松紧就不对了，先报告，再决定要不要重跑 C（+4.6 h）。

### 4.3 S3：A·def、C·anc 并行（2 张卡，约 4.5 h）

两组各 8000 次（代码默认：规划器从 3000 开始更新，command 标签，replay 自动接上 S2 的），每 500 次存一次。

| 组 | 起点 | 开关 |
|---|---|---|
| A·def | A m10000 | 代码默认（EO75 参考环境 + LABEL_KEEP）；`ACP_KL_TEACHER ACP_KL_CLIP_W ACP_KL_PROBE=0.05`（只记录） |
| C·anc | C m10000 | `--agent.eta-obs-max 1.0`、`ACP_LABEL_KEEP=0`；`ACP_KL_REF=on ACP_KL_PLAN=on`（goal 环境按地形用 EO75 S3 中位数的 δ_b，起身不锚；S3 λ₀ (a) 0.077 / (b) 0.023）、`ACP_PLANNER_KL=on`；老师、clip 权重、探针同上 |

- 训练约 3.1 h；m4000、m8000 评测约 1.3 h。
- goal 环境的 δ_b 也是旧线（EO75 S3 m10000 对旧 S1）量的；S3 结束后在 A·def m8000 上用新老师重量一次，只记录。

### 4.4 时间表

| 顺序 | 内容 | 卡 | 墙钟 | 累计（12-16 01:08 起） |
|---|---|---|---|---|
| 1 | S1 训练到 40000 | 1 | 8.9 h | 约 10:00 |
| 2 | S1 m30–40k 评测、老师评测、规划器预训练 | 1 | 1.7 h | 约 11:45 |
| 3 | S2 A ‖ C（训练 + 评测） | 2 | 4.6 h | 约 16:20 |
| 4 | S3 A·def ‖ C·anc（训练 + 评测） | 2 | 4.5 h | 约 21:00 |

合计约 20 h、约 30 卡时。S1 要续训到 50000 时 +3 h；C 要重跑时 +4.6 h。磁盘约 10 GB（`/data` 剩 6 TB）。

## 5. 评测

**S1**：每 2000 次的分族跟踪曲线（`eval/curve_clips/summary.tsv`）；S1_FINAL 的老师评测（`eval/s1_m<k>/clips/teacher_ref.json`）。

**S2（A、C 的 m10000）**：

1. 阶段 0 逐 clip 闭环跟踪，参考接触目标（`eval_tracker.py --contact-source reference`，96 clip × 16 回合），和 S1_FINAL 并排；
2. 手接触率：攀爬 / 梯子 / 起身（和设计文档第 2 节的 `arm_contact_s1s2` 同一种评测；脚本在服务器上，用之前先核对）；
3. 规划器输入的跟踪（`eval_tracker.py`，默认接触来源）；
4. 目标平移后的跟随度（`eval_tracker_targets.py`）；
5. `gait_diag`、`foot_precision`（beam / stones 的落脚误差和速度）；
6. 训练日志：分族 D、λ、锚梯度占比、探针环境的闭环失败率。

**S3（A·def、C·anc 的 m4000、m8000）**：`evaluate_all` 串联赛道 64 次、`eval_goal` L0–3 每地形 64 回合、梯子 L0–2、阶段 0 跟踪、手接触率、`foot_precision`、`gait_diag`；训练日志里规划器在梯子 / 攀爬上给手目标的比例。

## 6. 判定

**S2（C 对 A）**：

| 看什么 | 通过条件 |
|---|---|
| S1 擅长的 clip（w_clip = 1） | 阶段 0 成功率平均 ≥ S1_FINAL − 0.05，且不低于 A |
| 手接触 | 攀爬 / 梯子 / 起身都高于 A，且 ≥ S1_FINAL 的 90 % |
| w_clip = 0 的 clip | 不低于 A |
| 规划器输入的跟踪 | ≥ A − 0.02 |
| λ 和锚梯度占比 | 后半段 λ 没有长期顶在上限，锚梯度占比没有长期 > 0.5 |

C 没通过时先查原因（δ 不对，还是锚本身不够），不直接进 S3。

**S3（C·anc 对 A·def）**：串联赛道总成功率和分地形平均 ≥ A·def；梯子 L0 > 0，且不在 S3 前 1000 次就掉光；阶段 0 跟踪相对本组 S2 m10000 掉得比 A·def 少。都满足就去掉 EO75，新正则改成默认开（另开提交）。

## 7. 这次不做的，以及它的代价

- 不做 S2 的 C'（只有 (a)）、C0（不锚，只把动作正则乘 3）：答不了"(b) 要不要"和"通用动作正则够不够"。
- 不做 S3 的 A·anc、C·def：C·anc 好过 A·def 时，分不开功劳在 S2 还是 S3。
- 规划器锚和跟踪器锚一起上，分不开各自的贡献。
- 只有 seed 1。

如果 C·anc 明显好，再补 A·anc / C·def 拆开 S2、S3 的贡献；如果差不多，先看 D、λ、锚梯度占比判断锚有没有起作用。

## 8. 进度

- 12-16 01:03 第一次启动 S1（GPU1）。发现 S1 一个进程占满 31.5 GB，原计划同卡边训边评测放不下，停掉改成"训完再评"。被 SIGKILL 的进程让 GPU1 停在 100 % 利用率、无进程（stuck）；12-16 跑一个 1 秒的 torch 小任务后恢复。
- 12-16 01:08 S1 重新启动（GPU4，b21b823）。启动日志确认：scan 三项开、不对称标签 `label_neg [4,1]` / `body_w [3,1]`、v10、bins 先验占比同上。
- 12-16 实现 `ACP_PLANNER_KL`（见 HISTORY 改动记录），冒烟通过；REFBC 确认已由默认的 command 标签提供，不另外实现。
- 12-16 02:08 串联脚本上线（用户要求实验自动接下去）：`/data/miku/work/klt_scan_g1_chain.sh`（只用 CPU，pid 在 `runs/launch/klt_scan_chain.pid`）等 S1 流水线 ALL_DONE，然后 A 线接 S1 的卡、C 线挑另一张空卡（按 launch.sh 同样的规则：clean / ghost、CPU < 80 %、本组最多 2 张卡；没卡每 10 分钟重试，最多 24 h），两条线各跑 `/data/miku/work/klt_scan_g1_line.sh A|C`：S2 10000 → S2 评测（阶段 0 跟踪参考 / 规划器、手接触、gait；A 线另跑 S1 手接触基线和新老师的 kl_probe 标定，只记录）→ S3 8000 → S3 m4000 / m8000 评测（串联赛道、eval_goal L0–3、阶段 0 跟踪、gait、foot_precision）。代码固定在 worktree `InstinctMJ-KLT-SCAN-G1-S23` @fed8e97。冒烟（SCAN-G1 S1 m30000 + 它的预训练规划器、v9，S2 / S3 各 30 次，评测缩小）：A、C 两条线都 ALL_DONE，所有评测都有产物；产物在 `runs/instinctmj/debug/20261216_klt_chain_smoke/`。日志：`exp/KLT-SCAN-G1/logs/pipeline/{s1,chain,A,C}.log`。
