# 项目记录

记录两类事：**代码改动**、**训练 / 评测**。数据集每一版的内容和改动不写在这里，见 `docs/datasets/README.md`（索引）和 `docs/datasets/<场景>.md`；这里只记"训练用的数据集换成了哪一版、为什么"。

规则：
- 每次提交改动后，在「改动记录」对应日期下面最上方加一节；每次启动训练或评测、或者拿到结果后，在「训练 / 评测记录」里加一节或补全那一节。新的写在上面。
- 每个功能点至少讲清楚：**改了什么、为什么改、怎么开关（默认值）、怎么验证的 / 结果**。实现细节看代码和提交说明，不在这里展开。
- 时间一律是北京时间（2026 年）。commit 写短哈希，还没提交就写"未提交"，提交后补上。

模板：

```
#### <功能名>（<commit>）
- 改动：
- 原因：
- 开关 / 默认：
- 验证：
- 实验效果：（没出来先写"待补"，出结果后补上）
```

```
#### <run 名>（<开始日期>，<机器> GPU<n>）
- 代码：<commit>（worktree 路径）；数据：<ACP_DATASET>；开关：<ACP_*>；迭代：<S1/S2/S3>
- 验证什么：
- 结果：
- 结论 / 后续：
- 产物：服务器 <路径>；本地 logs/eval/<目录>
```

---

## 一、改动记录

### 2026-12-21

#### 默认分支改名 g1_scan_reconstract → g1_scan_reconstruct（226eaca）
- 改动：默认分支改名为 `g1_scan_reconstruct`，push 新分支，删掉远端 `origin/g1_scan_reconstract`；`CLAUDE.md`、`AGENTS.md` 里的默认分支跟着改。本文件和 `docs/plans/` 里的旧名是历史记录，不改。
- 原因：旧名把 reconstruct 拼错了。用户确认旧分支没人在用，可以删。
- 开关 / 默认：无。
- 验证：新分支和旧分支指向同一个提交（551b0b7），push 后 `git status -sb` 显示跟踪 `origin/g1_scan_reconstruct`。服务器上的 worktree 需要各自 `git fetch --prune` 后切到新分支。
- 实验效果：不涉及。

### 2026-12-17

#### S3 goal 环境 gap / beam / ladder / stepping_stones 出生点改到障碍前 0.5 m（用户要求，59cb1d6）
- 原因：用户 12-17 要求。这四类地形原来的出生区域离第一个障碍 1.2–5.2 m（gap x = -4.5 ± 0.8 m，beam / 梅花桩 -4.7 ± 0.8 m；梯子在最低横档前 1.9–2.9 m），每回合先走一段平地。
- 改动：
  - `goal_terrains.SPAWN_DIST = 0.5`：这四类的出生点 x = 第一个障碍边缘 − 0.5 m，前进方向不再抖动。边缘是 gap 的第一道坑沿、beam 的梁起点、梅花桩的起始平台边缘、梯子最低横档的前表面，和 `first_obstacle_x` / `eval_goal --spawn-dist` 是同一个定义。横向抖动（gap ±1.0 m，其余三类中线 ±0.05 m）、朝向噪声（±0.05 rad）和目标区域都不变。stairs_up / stairs_down / climb_over / getup 的出生区域不变。
  - `check_goal_terrains.py`：多一项检查，这四类每一级的出生点到 `first_obstacle_x` 的距离是 0.5 m（边缘按 1 cm 网格找，所以允许 0.50–0.51 m），且 x 不抖动。
  - `gait_diag.py`：gap / beam / stepping_stones 的平地统计窗口在新出生点的后面，脚本里把这三类的出生区域放回原来的 -4.5 / -4.7 ± 0.8 m（`FAR_SPAWN_X`），统计口径不变。
- 开关 / 默认：没有开关，默认生效；距离是常量 `SPAWN_DIST`。
- 注意：
  - `goal_progress` 用的出生→目标距离 `progress_ref` 跟着变短：gap 9.0 → 5.2–7.5 m，beam 9.4 → 6.5–7.2 m，梅花桩 9.4 → 5.9–7.2 m，梯子 5.1–7.1 → 3.3–5.4 m。
  - `eval_goal` 默认的 `--spawn-dist 0.5` 在这四类上和训练的出生位置一样（评测没有横向抖动和朝向噪声）；`--spawn-dist 0` 用的是训练的出生区域，现在也是 0.5 m。
  - `evaluate_all` 的赛道按 tile 的出生点 → 目标点切段，这四类的段起点变成障碍前 0.5 m，赛道变短，数字和旧赛道不可比。脚本没改，也没重跑。
  - 从旧 checkpoint 续训时这四类的起步距离变了；已经在跑的 run 用固定提交的 worktree，不受影响。
- 验证（5090D-17，全部在 CPU 上；8 张卡都有别人的任务，`pick.sh debug` 没有可用的卡）：
  - `check_goal_terrains.py` 通过（190 个 tile，含新加的检查）。
  - 用训练默认的 arena（种子 0）逐级打印：四类 L0–L9 采样的出生点到边缘都是 0.500 / 0.510 m，出生点在表面上；其它四类和改动前一样。
  - 在 `Instinct-ACP-Stage3-G1-v1`（Play 配置，CPU，160 个 goal 环境 = 4 类 × 10 级 × 4）上实际 reset 3 轮：骨盆到边缘 0.500–0.510 m，横向和朝向在各自范围内，骨盆高 0.78–0.83 m；零动作走 10 步没有任何终止，脚以外的身体对地形的接触力是 0 N（脚 913–2186 N）。CPU 上去掉了只能在 CUDA 上算的 `contact_violation`（它本来只作用于参考环境）。
  - `gait_diag`：import 通过，在 Play 配置上单独执行那几行覆盖，三类的出生 x 回到 -5.3…-3.7 / -5.5…-3.9 m。
  - **没跑**：`check_stage3`、`gait_diag` / `eval_goal` / `evaluate_all` 整个脚本、短训练、策略评测（都要 GPU）。
- 实验效果：待补（新出生点下 S3 这四类的课程等级和分级成功率）。

#### eval_tracker_teacher：老师执行规划器命令的闭环评测（09e6f26）
- 原因：命令偏差统计只给出“规划器命令离参考多远”的上限，分不清规划器是给错了还是选了另一个可行落点。要直接看 S1 老师拿到 S2 规划器的命令后闭环做得怎么样（老师锚 (b) 的前提）。
- 改动：新增 `scripts/acp/eval_tracker_teacher.py <老师 checkpoint> <带规划器的 checkpoint> <eval_tracker 参数>`。评测流程就是 `eval_tracker`，只把 actor 和策略观测归一化换成老师的，规划器用被评测 checkpoint 的。
- 开关 / 默认：没有开关，独立的诊断脚本。
- 验证：5090D-17 GPU1。对照（Track 任务 + 参考命令）得到 success 0.870，和 S1 m36000 自己的评测（0.87）一致，说明换权重的路径是对的；Stage2 任务下日志显示规划器已加载，三组 96 段 × 16 回合全部 exit 0。
- 实验效果：见「训练 / 评测记录」的「KLT-SCAN-G1：规划器命令偏多少时 S1 的回答开始不可靠」结果 (3)。

#### kl_probe 命令偏差统计 + eval_tracker_targets 的 noise / bias / hands_none 扰动（488065e）
- 原因：用户 12-17 要求看“规划器的接触目标偏离参考多少时，S1 老师的回答开始不可靠”（老师锚 (b) 用带规划器命令的观测 o_plan 问老师）。`kl_probe.py` 之前只统计 o_ref 和 o_plan 是否不同，不记差多少；`eval_tracker_targets.py` 只有整组去掉目标和固定 0.15 m 的平移。
- 改动：
  - `rl/acp/runner.py` 的 `_imagine`：锚的每个采样步多存一份不带观测噪声的两套命令 `Kcmd` =（参考目标、有效位、规划器目标、有效位、该行是否观测规划器命令）。只多存引用，训练的计算不变。
  - `scripts/acp/kl_probe.py`：多一段 command deviation 输出和 JSON 的 `command`。按“两套命令给的是同一组身体时的最大目标距离（分界 0.05 / 0.10 / 0.15 / 0.20 / 0.30 / 0.50 m）、规划器少给身体、多给身体”分桶，每桶给占比、T_cmd（老师的动作从无噪声参考命令换成规划器命令后的均方变化）、T_noise（老师在训练用的 ±0.1 m 观测噪声下的同一量）、S_cmd（学生的同一量）、D_ref / D_plan；另按脚 / 手 / 其它身体和按动作族给少给、多给的比例和目标距离。T_cmd 只说明老师的回答变了多少，不说明回答好不好。
  - `scripts/acp/eval_tracker_targets.py`：新增 `noise:<a>`（每步重新抽的 ±a m 均匀噪声；训练时的观测噪声相当于 noise:0.1）、`bias:<r>`（每个 env 固定一个水平方向，所有有效目标整回合平移 r m）、`hands_none`、`shift_yn`。
- 开关 / 默认：没有新开关。新输出和新扰动类型只在这两个诊断脚本里，训练的默认行为不变。
- 验证：5090D-17 GPU1 冒烟（probe C 1 批 + 3 段动作 × 4 种扰动）通过，随后正式跑完 probe C / A 和 12 种扰动，全部 exit 0；probe 输出“参考目标落在有效位之外”为 0.00 %。提交前只把 `kl_probe.py` 两个常量挪到 `HAND_FAMILIES` 的 docstring 之后，这一步只做了 `py_compile`。**没做**：改 `_imagine` 之后没有跑短训练确认训练数值不变。
- 实验效果：见「训练 / 评测记录」的「KLT-SCAN-G1：规划器命令偏多少时 S1 的回答开始不可靠」。

#### eval_goal：落地 / 后退 / 一次过统计
- 原因：S3 策略在 climb_over 上“爬上去、摔下来、调整再走”也算成功（`goal_fall` 只在梯子上有 `fall_floor`），成功率看不出这种差别。要比较 A·def / C·anc 的重试情况，并在收紧 goal 环境的锚、给 climb_over 加终止条件之前先有统一口径。
- 改动（`scripts/acp/eval_goal.py`）：每回合多记 `low`（骨盆曾低于 tile 地面以上 `--low-floor`）、`retreats`（骨盆越过第一个障碍边沿 `--retreat-margin` 之后又退回到边沿前同样距离的次数）、`clean`（成功且两者都没有，即一次过）。每级 / 每类 / 总体多出 `clean`、`low`、`retreat`、`success_low`、`success_retreat`，打印表多 `clean`、`s+low`、`s+retr` 三列。原有字段和数值不变。
- 开关 / 默认：`--low-floor 0.45`（= `LADDER_FALL_FLOOR`）、`--retreat-margin 0.15`；没有开关，默认统计。
- 注意：`low` 只在路线位于地面以上的地形有意义（climb_over、梯子、上楼梯）；带坑地形的地面是坑底，起身地形一开始就低于阈值。`retreats` 只看前后位置，站在箱前把骨盆探过边沿超过 0.15 m 再退回来也算一次。
- 验证：5090D-17 GPU1，C·anc S3 m8000，`--types '^climb_over$' --levels 0,5 --episodes 32 --num-envs 256`（paper）跑通：L0 success .84、L5 .00；两级平均 clean .375 + success_low .047 = success .422，success_retreat 0。另用 numpy 按同样的表达式跑了合成轨迹（后退 1 次 / 2 次、在边沿余量内探身、无边沿、落地），结果符合预期。**没做**：对照视频核对被标记的回合；其它地形没跑。
- 实验效果：A·def / C·anc S3 m8000（都是在旧箱高 0.40 → 0.95 m 上训练的），新箱高 climb_over L0–L9 各 100 回合（paper）：A·def success .394、clean .264、success_low .130、success_retreat .004；C·anc success .156、clean .143、success_low .013、success_retreat .002。A·def 的成功里约 1/3 有落地，C·anc 约 1/12；后退两组都很少。分级数字见「训练 / 评测记录」的「KLT-SCAN-G1 S3 锚重标定」一节。被标记的回合仍然没有对照视频核对。
#### S3 goal 环境低难度地形：gap 加宽、梅花桩打乱节奏（用户要求）
- 原因：用户观察到低难度的 gap 和梅花桩用平常步幅直接迈过就能走，不需要瞄准落脚点，课程难度升不上去。代码上：成功判定只看是否到达目标；`commanded_contact_miss` 的落脚失误以规划器目标点为基准，不看桩 / 坑沿。成因没有单独做实验验证。
- 改动（`goal_terrains.py`）：
  - gap：宽度由 0.10 → 0.65 m 改为 0.30 → 0.65 m（`GAP_WIDTH`，线性插值）；坑数不变。
  - stepping_stones L0–L5：每一步独立取 U(a−0.12, a+0.12)，截到 0.18–0.56 m（pattern=`irregular`；L0 实际均值 0.25 m，不再是 0.20 m）；每个桩再向外侧偏 U(0, 0.05) m（只向外，两排不会并在一起）。L0–L2 原来是等步距，L3–L5 原来是 equal / closing / opening。L6–L9 不变。
- 开关 / 默认：没有开关，默认生效。
- 注意：gap 和梅花桩 L0–L5 的评测数字与旧地形不可比；从旧 checkpoint 续训时课程等级对应的地形变了。`kl_anchor.GOAL_DELTA` 是旧地形下量的，没改。
- 验证：5090D-17 上 `check_goal_terrains.py` 通过（190 个 tile）；L0–L9 gap 为 0.30、0.339、…、0.65 m。**没跑**：`check_stage3`、短训练、策略评测。
- 实验效果：待补（新地形上训练后的 gap / 梅花桩课程等级与分级成功率）。

#### S3 goal 环境 climb_over 箱高改为 0.55 → 1.00 m（用户要求）
- 原因：旧的 0.40 → 0.95 m 里 L0–L3（0.40 / 0.46 / 0.52 / 0.58 m）都比数据集里最矮的箱子低。`sets/g1_main/v10` 的 `climbing` 只有 5 段：箱顶 0.59、0.76（3 段）、0.94 m；`ladder_climbing`（10 m 是梯子结构）、`stairs`（1.41 m 是台阶）、其它类别没有可手撑的整宽箱。RP1 那边的 climb_yzq（0.6–0.76 m）、vault（0.49 / 0.64 / 0.77 m）不在 G1 的 v10 里。KLT-SCAN-G1 的 S2 评测里 climb_over L0 是 0.00 / 0.03，L2、L3 却有 0.6–0.7；S1（m36000 + 自带规划器）L0 也只有 0.03，低箱不在 S1 的动作里是一个可能的原因（没验证）。
- 改动：`goal_terrains.CLIMB_OVER_H = (0.55, 1.00)`，`build_climb_over` 的高度在 L0 → L9 之间线性插值（每级 0.05 m：0.55、0.60、…、1.00）；箱深 U(0.7, 1.3) m 不变；docstring 改成 v10 的实际口径。
- 开关 / 默认：没有开关，默认生效。旧高度 0.40 → 0.95 m。
- 注意：梯子最低子目标 `LADDER_GOAL_MIN_HEIGHT` = 0.986 m，现在比 climb_over 最高（1.00 m）低 1.4 cm，该常量注释里"climb_over 最高 0.95 m、不爬梯子够不到"的前提不再严格成立，没改，待定。`kl_anchor.GOAL_DELTA['climb_over']`（0.97）是旧高度下量的。已训练的 A·def / C·anc 是在旧高度上训练的，新地形上的数字与它们之前的不可比，要重训或至少从 S2 重跑 S3。
- 验证：5090D-17 上单独加载改后的 `goal_terrains.py`，L0–L9 的 `build_climb_over` 高度和箱顶都是 0.55、0.60、…、1.00。**没跑**：`check_goal_terrains`、`check_stage3`、短训练。
- 实验效果：待补（新箱高下 S3 的 climb_over 分级成功率、与旧高度的对照）。

### 2026-12-16

#### 评测从障碍前 0.5 m 起步：eval_goal `--spawn-dist`、evaluate_all 接近点 `--pre-tol`（用户 12-16 要求）
- 原因：goal 评测默认从 tile 的出生区域（离障碍 2–5 m）起步，成功率里掺着一段平地行走；串联赛道上一段的目标只要求到 `--xy-tol` 内，下一段起步时机器人可能偏离中心线。要看的是障碍本身，每段都从同样的短距离起步。
- 改动：
  - `goal_terrains.first_obstacle_x(tile)`：出生点到目标点这条线上第一个障碍边缘的 tile 内 x（线下表面和出生点高度差 > 3 cm，或线两侧 ±0.3 m 比出生点低 3 cm 以上，即梅花桩 / 独木桥旁的坑）；旋转盒（vault 墙）不计，没有边缘（平地、起身）返回 None。
  - `eval_goal.py --spawn-dist`（默认 0.5）：有边缘的 tile（起身除外）出生在边缘前 0.5 m、中心线上、朝向固定为前进方向、出生位置不抖动；`--spawn-dist 0` 回到训练的出生区域和朝向噪声。
  - `evaluate_all.py --pre-dist 0.5 --pre-tol 0.3`：除第一段外每段先给接近点（边缘前 0.5 m 的中心线），到达后切到本段目标；接近算进本段用时和超时；摔倒 / 超时后复位到接近点；渲染里接近点是黄色球。`--pre-tol 0` 全部关掉。
- 开关 / 默认：两个脚本都默认开（上面的默认值）。**默认值变了：之后的 goal / 串联赛道数字和 12-16 之前的不同口径**（KLT-SCAN-G1 的 S2 / S3 评测在固定 worktree 里跑，用旧口径）。
- 验证：三个文件 `py_compile` 通过；5090D-17 上对 8 种训练地形（L0 / L5 / L9）调 `first_obstacle_x`：climb_over 恒为 x≈0.01（箱子起点）、梯子随高度从 1.18 到 −0.26、起身 None，数值合理。**没跑**：两个脚本的端到端评测（`eval_goal` 带新默认、`evaluate_all` 带接近点）、渲染。
- 实验效果：待补（新口径下 A·def / C·anc 的 goal 和串联赛道，与旧口径的对照）。

#### Stage 3 规划器锚 ACP_PLANNER_KL（KLT-SCAN-G1 C·anc），默认关（b94297f）
- 改动：新增 `rl/acp/planner_anchor.py`。S3 每个规划器优化步（含 burst）多加一项：当前规划器对冻结老师的 KL，老师 = 这次 S3 起点的规划器（从 S2 m10000 起训时就是 S2 规划器），KL_aff = Σ_b p0_b·KL(α0_b‖α_b)、KL_occ = 伯努利 KL（BCE 减老师熵），在 replay 的 goal 状态上算（按地形均匀、再按 tile 均匀抽 1024 个），按地形加权，λ 从 `planner_update_start_iter` 起线性退火。`PlannerTrainer` 加 `aux` 钩子；老师存进 sidecar（`planner_kl_teacher`），续训恢复；burst 日志多打 kl aff / occ / λ，tensorboard `planner/kl_aff`、`kl_occ`、`kl_lambda`。
- 原因：S3 里规划器继续在自己的 replay 上训，goal 回合用的是自己成功回合的 hindsight 标签，没有东西把它拉在 S2 学到的东西附近；S2EXP-G1-frozen6k 里梯子手部 recall 从 1.00 掉到 0.19。设计见 `docs/plans/kl_teacher_anchor_g1.md` 第 5 节。参考标签 BC（REFBC）不另外实现：12-15 起 S2 / S3 默认 command 标签，参考回合的标签就是参考接触目标，S2 还混 25 % S1 预训练 replay（同样是 command 标签），A / C 都有。
- 开关 / 默认：默认关。`ACP_PLANNER_KL=on` = λ 1 → 0.1、T 5000、beam / stepping_stones 权重 0；`λ0[,λ_min[,T]][,地形:w,...]` 自定义。只在 S3 有效（S2 设了直接报错）。
- 验证（5090D-17，SCAN-G1 S3-c m10000 续训，scan 默认、v9、不对称标签 off，`ACP_PLANNER_KL=on` + 跟踪器锚，规划器从 10010 起每次迭代 1 步）：
  - 启动日志：λ 1.0 → 0.1、类型权重正确；从 replay 恢复 87281 个 goal 样本。
  - planner/kl_aff、kl_occ：第一步 0.019（老师 = 起点规划器）；规划器头几步被拉偏（occupancy loss 10020 时 1.11，kl_occ 9.2）后被拉回，10080 时 kl_aff 0.25、kl_occ 0.12；affordance 3.6、occupancy 0.075，KL 和规划器 loss 同量级；λ 0.9996 → 0.9879，和 5000 次的线性退火一致。
  - sidecar 里有 `planner_kl_teacher`（35 个张量）；从 m10080 续训 10 次：`[planner-kl] teacher restored from the sidecar`，跟踪器锚的 λ 也恢复了。
  - 附带发现：第一次冒烟自动恢复了 12-13 的 S3 转移 replay，wm loss 2400–5700、想象存活 0.16–0.35（从第一次迭代就这样，和锚无关）；续训那次没恢复转移 replay，wm loss 0.29。12-13 的转移 replay 和现在的代码不兼容，KLT-SCAN-G1 的 replay 都由同一份代码写，不受影响。
  - 没测：S3 从 S2 起训的完整流程里（3000 次以后 burst）KL 的量级，留给正式 run 的日志看。
- 实验效果：待补（KLT-SCAN-G1 C·anc 对 A·def）。

### 2026-12-15

#### KL 锚：goal 环境 δ_b 按地形取 EO75 S3 中位数、标定值写成开关默认值；eval_tracker 收进阶段 0 跟踪的两个功能
- 原因：KLT-G1 第 1 步标定后，原计划 goal 环境 δ_b = δ_a 太紧。EO75 S3 m10000 在 goal 环境离 S1 的 D 约 1.0（梯子 1.8），但能过大部分 goal 地形；S1 当控制器在 goal L0 总成功率只有 0.22（EO75 S2 0.47）。δ_b = 0.20 会让 λ 一路翻倍，把策略拉回一个过不去的老师。用户 12-15 同意改成按地形取 EO75 S3 中位数、起身不锚。另外 teacher_cmp 用的 scratch 脚本 `eval_tracker_phase_cur.py`（失败时的 clip 进度、强制接触来源）要收进仓库。
- 改动：
  - `rl/acp/kl_anchor.py`：标定值写成常量 `DELTA = 0.20`、`LAMBDA0`（S2 (a) 0.67 / (b) 0.70，S3 (a) 0.077 / (b) 0.023）、`GOAL_DELTA`（stairs_up 0.92、stairs_down 1.05、gap 0.97、beam 1.02、stepping_stones 1.01、climb_over 0.97、ladder 1.81、getup 不锚）。`ACP_KL_REF` / `ACP_KL_PLAN` 新增取值 `on`（按阶段取标定值）；省略 `@λ₀` 时也按阶段取（以前是 1）。`ACP_KL_PLAN` 的头一个 δ 只管参考环境，goal 环境默认用 `GOAL_DELTA`，可用 `地形:δ` 覆盖、`地形:off` 关掉；关掉的地形不进 (b) 的 loss 和梯度诊断，D 照常记录。只设 `ACP_KL_TEACHER` 仍然只记录。
  - `scripts/acp/eval_tracker.py`：每个 clip 输出 `fail_progress`（没走到 clip 结尾的回合结束时的 clip 进度）；新增 `--contact-source reference|planner`（替代 scratch 的 `EVAL_SRC` 猴子补丁），JSON 里记录 `contact_source`。
  - `docs/plans/kl_teacher_anchor_g1.md`：4.8 节换成新表和原因，4.9 节记下 goal 命令不是分布外，第 6 节改开关写法。
- 开关 / 默认：锚仍然默认关（不设 `ACP_KL_TEACHER` 训练不变）。实验组写法：`ACP_KL_TEACHER=<S1 ckpt> ACP_KL_CLIP_W=<tsv> ACP_KL_REF=on ACP_KL_PLAN=on`。
- 验证（5090D-17，v9，`ACP_SCAN_POOL/NOISE/OCCLUSION=off`、`ACP_LABEL_KEEP=0`）：
  - 解析：`on` 在 S2 / S3 分别给出 (0.20, 0.67/0.70) 和 (0.20, 0.077/0.023)；`0.2@0,getup:2.0,ladder:off`、非法值报错都符合预期。
  - S3 冒烟（EO75 S2 m10000 起 80 次，`klt_smoke_s3_def`）：启动日志 7 个 goal 地形的 δ 和表一致，`not anchored: ['plan_goal/getup']`；getup 的 λ 一直是 0。第 50 次自适应后参考环境 (a) λ 0.077 → 0.154（D 0.34 > 1.5·0.20），goal 各地形 λ 0.023 → 0.012（D 0.2–0.4，远低于 δ/1.5）；锚梯度占比 (a) 约 0.1、(b) 约 0.01。
  - S3 开销：同一张卡先后跑不带锚的 80 次（`klt_smoke_s3_nokl`），第 30–80 次带锚平均 0.946、不带锚 0.962 it/s，慢约 1.7 %；第 10–20 次 0.98 / 1.02，慢约 3 %；显存多 0.2 GB。带锚那次前半段 GPU1 上同时跑了两个短评测，数字偏保守。
  - eval_tracker：EO75 S2 m10000、梯子 4 个 clip、`--contact-source reference`，8 回合，success 4 个都是 1.00，和 teacher_cmp 的 scratch 结果（16 回合，1.00）一致；`fail_progress`、`contact_source` 写进了 JSON。不关 scan 开关时同一个 checkpoint 得 0（当前默认的 scan 处理和这个旧 checkpoint 不一致），评测旧 checkpoint 要像 KLT 的其它命令一样关掉。`--contact-source planner` 没有单独测。
- 实验效果：待补（第 2 步 S2 四组、第 3 步 S3 2×2）。
#### 跟踪器的 S1 老师锚（KL 锚，KLT-G1 第 1 步），默认关（7fd0c0d）
- 改动：新增 `rl/acp/kl_anchor.py`：动作距离 D = ‖π − π₁‖² / A（π₁ = 冻结的 S1 actor，用它自己的归一化器），(a) 反事实参考观测、(b) 实际执行的观测两种锚，每组自适应 λ（不退火）、按 clip 加权。S2 的策略更新（CUDA graph 内）和 S3 的更新（参考环境 (a)+(b)，goal 环境按地形类型 (b)）都接上；探针环境执行参考目标，只用于监控。新增 `scripts/acp/kl_probe.py`（测已有 checkpoint 相对 S1 的 D 分布和梯度范数，标定 δ、λ₀）、`scripts/acp/kl_clip_weights.py`（由第 0 步评测生成 clip 权重表）。
- 原因：η_obs → 1 以后跟踪器再也看不到参考接触目标，S1 的接触跟踪（梯子 / 攀爬 / 起身的手接触）会被遗忘；EO75 靠 25 % 环境真的执行参考目标来保，代价见 `docs/plans/kl_teacher_anchor_g1.md` 第 2 节。锚只在输出上和 S1 比对，不执行。
- 开关 / 默认：全部默认关，不设 `ACP_KL_TEACHER` 时训练不变。`ACP_KL_TEACHER=<S1 ckpt>`、`ACP_KL_REF=δ[@λ₀]`、`ACP_KL_PLAN=δ[@λ₀][,地形:δ,...]`、`ACP_KL_CLIP_W=<tsv>`、`ACP_KL_PROBE=<比例>`。
- 验证：5090D-17、v9。编译通过；S1 m50000 对自己测 D 在所有族上都是 0；S2 冒烟带锚 130 次、不带锚 60 次，S3 冒烟 60 次，D、λ 都有日志、没有报错；三个已有 checkpoint 的标定见「训练 / 评测记录」KLT-G1 第 1 步。速度：S2 冒烟（tensorboard `perf/it_per_s`，同一张卡先后跑）第 30–60 次带锚 1.10、不带锚 1.11 it/s，第 10–20 次 1.14 / 1.17，慢约 1–2 %（目标 ≤ 15 %）；两次不是同时跑的，S3 没有不带锚的冒烟对照，S3 的开销没测。
- 实验效果：待补（第 2 步 S2 四组对照）。
#### 不对称接触标签项默认开：ACP_LABEL_NEG=4,1、ACP_LABEL_BODY_W=3,1（bb08b40）
- 改动：`acp_env_cfg.label_asym_params` 在变量不设时用 `LABEL_ASYM_DEFAULTS`（`ACP_LABEL_NEG` 4,1、`ACP_LABEL_BODY_W` 3,1，即 yzq formal / LBLASYM-G1 lbl 组的值）。三个阶段的参考跟踪 `track_contact_label` 都用它（S2 / S3 有 `ACP_LABEL_KEEP`，参考接触标签不退火），想象里同一套参数（`params/env.yaml` 里记录）。
- 原因：用户 12-15。LBLASYM-G1（S1 8000 / S2 10000 / S3 6000，v10）S3 m6000 分地形 lbl / ctrl：平均 .705 / .564，beam .58 / 0，stones .19 / 0，stairs_up .90 / .65；梯子两组都是 0（S1 太短）。
- 开关 / 默认：默认开；`ACP_LABEL_NEG=off ACP_LABEL_BODY_W=off` 回到论文的对称项（12-15 之前没设这两个变量的 run，包括 SCAN-G1 / S3D3K，评测不受影响，但续训要加这两个 off）；单独设一个只改那一个。
- 验证：本地按变量组合检查解析（不设 → 4,1 / 3,1；两个 off → 无参数 = 论文；`ACP_LABEL_NEG=2,1` → 2,1 + 默认 3,1）。用户要求不跑冒烟；这组值在 LBLASYM-G1 的 S1 / S2 / S3 正式 run 里用环境变量跑过同一条代码路径。
- 实验效果：和 LBLASYM-G1 lbl 组相同的设置，数字见上；在 S1 30000 + SCAN 默认配置下的效果待补。

#### 默认分支改成 g1_scan_reconstract；SCAN-G1-S3D3K 的 S2 / S3 设置改成代码默认值，S3 也用 command 标签（e1cb55f）
- 改动：
  - 分支：`acp_origin_reconstruct_g1` 合并进 `g1_scan_reconstract`（4f06578，只有 HISTORY 冲突，两边都保留）。合并带进来的会影响训练的变化：训练集默认 `sets/g1_main/v10`（4057f91），S3 梅花桩改成左右交替两列（a9252d9），不对称接触标签 `ACP_LABEL_NEG` / `ACP_LABEL_BODY_W`（197f22c，默认关）。`CLAUDE.md` / `AGENTS.md` 和仓库外的 fleet 配置（`repos.txt`、`projects/InstinctMJ.conf`、`Code/AGENTS.md`）的默认分支都改成 `g1_scan_reconstract`。
  - G1 / RP1 Stage 2 默认（`config/g1/rl_cfg.py`）：`planner_update_start_iter` 7000、`planner_burst_period` 300、`planner_burst_steps` 200、`planner_label_source` command、`planner_pretrain_replay` auto（planner checkpoint 同目录下的 `replay_train.pt`，每个 batch 25 %）、`save_replays_on_finish` True。
  - G1 / RP1 Stage 3 默认（`config/g1/rl_stage3_cfg.py`）：`max_iterations` 8000、`save_interval` 500、`planner_update_start_iter` 3000、`planner_label_source` command（目标回合仍是 hindsight）、`planner_replay_init` / `transition_replay_init` auto（加载的 `model_<it>.pt` 同目录下的 `replay_<it>_planner.pt` / `_transitions.pt`；转移 replay 格式不合时跳过，比如 S2 的进 S3）、`save_replays_on_finish` True。
  - `pretrain_planner.py collect` 默认 `--labels command --train-steps 6000 --val-steps 1500`。
  - Stage 2 没有预训练 planner（没传 `planner_checkpoint`，checkpoint 里也没有 planner）而 `planner_update_start_iter` > 0 时打 WARNING（随机 planner 会一直冻结到 7000）。
- 原因：用户 12-15：以后默认用 scan 分支；不要靠一堆开关和启动脚本传参，复现直接 checkout 提交。SCAN-G1-S3D3K 的设置之前都是 `scan_g1_s2b.sh` / `scan_g1_s3d3k.sh` 传的 `--agent.*` 参数；用户另外要求 S3 也用 command 标签（S3D3K 的 S3 是默认 hindsight，replay 里 S2 的 command 样本和 S3 的 hindsight 样本混在一起）。
- 开关 / 默认：没有新开关，以上都是默认值；"auto" 找不到文件时等于关。回到旧行为用原来的参数（如 `--agent.planner-update-start-iter 0 --agent.planner-burst-period 0 --agent.planner-label-source hindsight --agent.planner-pretrain-replay ""`）。现在三个阶段只需要传起点：
  `pretrain_planner.py collect <S1>/model_30000.pt --out <P>` → `pretrain_planner.py train --out <P> --tag s30` → `instinct-train Instinct-ACP-Stage2-RP1-v1 --agent.load-run <S1> --agent.load-checkpoint model_30000.pt --agent.planner-checkpoint <P>/planner_s30.pt` → `instinct-train Instinct-ACP-Stage3-RP1-v1 --agent.load-run <S2> --agent.load-checkpoint model_10000.pt`（S1 默认 30000、S2 10000、S3 8000）。
  和 S3D3K 仍有的差别：S3 用 command 标签（S3D3K 是 hindsight）；数据集默认 v10（S3D3K 是 v9，严格复现加 `ACP_DATASET=~/Datasets/sets/g1_main/v9` 或 checkout 13c9513）；S3 梅花桩地形不同。
- 验证（5090D-17 GPU0，临时 worktree = 4f06578 + 本改动，`ACP_DATASET=v9` 以复用 SCAN-G1 的产物，只传起点路径，脚本 `runs/instinctmj/debug/smoke1215.sh`，日志 `runs/instinctmj/debug/20261215_defaults_smoke/`）：
  - collect（S1 m30000，100 + 50 步）：默认 command 标签，val 收到 3 个成功回合 436 条样本。
  - S2 从 S1 m30000 + `planner_s30.pt`，20 次：自动找到 `replay_train.pt`（55 万条，25 %），`labels command ... optimizer steps from iteration 7000`，结束时存了 `replay_20_{planner,transitions}.pt`。
  - S3 从 SCAN-G1 S2-B m10000，40 次：`labels command ... from iteration 3000`，自动恢复 S2 的 planner replay（34 万参考样本，command），S2 的转移 replay 字段不同被跳过；用 command 标签收进 11 个成功回合，没有报错；结束时存了 replay。
  - S3 从冒烟的 m40 续训到 45：自动恢复 `replay_40_transitions.pt`（264 × 2048）和 `replay_40_planner.pt`。
  - 没覆盖到：S2 的 burst（7300 起）和 S3 的 burst（3000 起）在冒烟里没触发。这两段代码没改，S2-B / S3D3K 的正式 run 里跑过；S3 用 command 标签更新 planner 的效果要等正式训练。
- 实验效果：待补（S3 command 标签 vs S3D3K 的 hindsight 还没有对照）。

### 2026-12-14

#### G1 训练集切到 sets/g1_main/v10：梅花桩多坑深（4057f91）
- 改动：`config/rp1/acp_tracking_cfg.py` 的 `MOTION_FOLDER` v9 → v10（96 条）。v10 = v9 + 9 条梅花桩片段各 3 个新坑深（0.5–0.8 / 0.8–1.2 / 1.2–1.5 m 各一，27 个都不同），构建 `builds/g1_main/v10/pit_depths.py` @ e4596ad，详见 `docs/datasets/g1_mix.md`。
- 原因：用户 12-14：同一段动作配不同深度的坑，增加地形多样性（v9 坑 0.48–0.64 m，S3 梅花桩格子 1.5 m）。
- 开关 / 默认：默认 v10；`ACP_DATASET=~/Datasets/sets/g1_main/v9` 回到旧集。v9 的 planner 预训练 replay（`S2EXP-G1/pretrain`）按片段存，和 v10 对不上，v10 上要重新 collect。
- 验证：见 g1_mix.md；训练冒烟见 LBLASYM-G1。
- 实验效果：待补（LBLASYM-G1）。

#### 不对称接触标签项 ACP_LABEL_NEG / ACP_LABEL_BODY_W（197f22c）
- 改动：`track_contact_label` 可选不对称形式（移植 yzq PartyMimic 的 `--label_neg` / `--body_w`，他的 A.73）：每个部位 `w_b · c_b · (f_b − (1 − f_b) · neg_b)` 再对 9 个部位取平均。参考不接触时碰到了罚 `neg_b`（论文是 1），`w_b` 是部位权重。两个变量都是 `<脚>,<其余>`（一个值 = 全部部位）；脚按名字取 `FEET`（脚踝 roll 连杆），不照搬 PartyMimic 的位置顺序（他的脚在第 0、1 位，我们在第 3、4 位）。env 奖励和想象奖励共用 `rewards.contact_label_value`；价值上界（`ACPMDP.max_step_reward`，Vm 和 reset bins 的 G_max）把这一项按最大值 mean(body_w) 算（4,1 / 3,1 时 1.44）。
- 原因：用户 12-14：平地拖步、不抬脚（上面 gait_diag 的分析：S2 结束时控制器就基本不抬脚）。对称形式下"双脚一直着地"在走路片段上仍是正分（参考 60 % 着地时每只脚 +0.2，完美迈步 +0.6）；neg=4 时变成 −1.0。yzq A.73：Stage 1 落脚次数 / 参考从 0.3–0.6 提到 1.06–1.24，`label_neg 4,1` 和 `body_w 3,1` 要一起开（只开 label_neg：0.85–1.09）。
- 开关 / 默认：`ACP_LABEL_NEG=4,1 ACP_LABEL_BODY_W=3,1`（yzq formal 的值）；不设 = 论文的对称项，和之前逐位一致（(1,1) 时公式相同，单测验证）。建 env 配置时读，记在 `params/env.yaml` 的 `track_contact_label.params`。作用于所有阶段的参考跟踪（S2 / S3 有 `ACP_LABEL_KEEP` 时这一项不退火；S3 只在参考 env 上）。
- 验证（5090D-17 GPU0，`runs/instinctmj/debug/20261214_label_asym/`）：CPU 单测（(1,1) = 对称项；左脚错碰 −4·3/9，对碰 +3/9，膝错碰 −1/9）；`check_stage3`（64 env，100 步）`track_contact_label` env / 想象差 0（均值 1.96），另外 3 项 FAIL（梯子子目标、retention、课程）12-12 footmiss 冒烟里就有，与本改动无关；S3 从 EO75 S3 m10000 续训 20 iter 正常，Vm 上界 38.0 → 42.4（+5 · 0.444 · dt / (1 − γ) = 4.4）；S1 从头 6 iter（wm-only 2）正常，env.yaml 记下了参数。
- 实验效果：待补。

#### 平地拖步、不抬脚的分析（gait_diag.py 9ab2ffe；12-14，不改训练代码）
- 现象（用户 12-14）：平地上走路拖着步子，不抬脚。
- 工具：`scripts/acp/gait_diag.py`：goal 环境，gap L0（−4.0…−0.8 m）/ climb_over L0（−3.0…−0.9 m）的平地段，每格 64 回合；统计每米步数、单脚离地时间占比、每步抬脚高度（踝连杆离地后最高点 − 离地时高度）、着地时滑动占比、每次离地时 planner 目标离脚的水平距离。结果 `runs/instinctmj/debug/20261214_gait/`。
- 结果（gap:0，climb_over:0 基本一样）：

  | checkpoint | 脚落点 miss | v m/s | 每米步数 | 抬脚 中位 / p90 | planner 步长 |
  |---|---|---|---|---|---|
  | EO75 S2 m10000（S3ADAPT/S3FOOT 起点） | — | 0.55 | 7.5 | 0.0 / 1.0 cm | 0.33 m |
  | SCAN S2 m10000（SCAN S3-c 起点） | — | 0.53 | 11.0 | 0.0 / 1.1 cm | 0.44 m |
  | S3ADAPT-EO75 m1000 / m8000 | 关 | 0.66 / 0.57 | 6.3 / 6.9 | 1.5 / 1.2 cm | 0.30 / 0.26 m |
  | S3FOOT-EO75 m1000 / m10000 | 开 | 0.58 / 0.53 | 7.8 / 10.7 | 1.3 / 0.9 cm | 0.19 m |
  | SCAN S3-c m2000 / m10000 | 开 | 0.68 / 0.48 | 9.7 / 14.1 | 0.6 / 0.7 cm | 0.16 m |
  | 参考：LAFAN1 走路 2 条 / gap 片段 38 条 | | 0.46–0.67 / 0.41–0.74 | 2.3–2.5 / 3.8–7.2 | 12–13 cm / 中位 3–9、p90 7–15 cm | 同一只脚 1 m / 0.2–0.56 m |

- 结论：
  1. 源头在控制器：S2 结束时控制器在 goal 环境（只有 planner 目标，没有参考动作）里就基本不抬脚，planner 要求的步长 0.33–0.44 m 还正常。
  2. Stage 3 奖励里没有任何项要求抬脚（slippage 只罚着地两步以上、脚速 > 0.5 m/s 的滑动，抬 1 cm 就能避开），正则项又偏向小动作，所以碎步一直保持。
  3. planner 用机器人自己的接触做 hindsight 标签，步长跟着碎步缩短（0.33 → 0.16–0.19 m），形成循环；`ACP_S3_FOOT_MISS` 让步子更碎（每米 6.9 → 10.7 步）。

#### Stage 3 梅花桩改成左右交替两列，按 G1 踏石片段分级（a9252d9）
- 改动：`build_stepping_stones` 改成左右交替的两列石块。第一块在左还是右随机；两列中心距每个格子取 U(0.26, 0.32) m，两列之间至少留 2 cm。L0→L9：平均步距 0.20→0.50 m；方石边长 0.26→0.20 m；石块数 5（L0–3）/ 6（L4–6）/ 7（L7–9）；每块横向扰动 0→±0.03 m；顶面 L0–6 和地面齐平，L7–9 U(±0.03) m。步距模式（`stone_steps`）：L0–2 等距；L3–5 加逐渐变小 / 变大（±0.08 m）；L6–9 再加长短交替、中间最长（0.08→0.12 m）；每一步都在 [0.18, 0.56] m 以内。平台边缘到第一块、最后一块到平台边缘都是一个平均步距。`foot_precision.py` 的踏石区间改成从 `params["centers"]` 算。
- 原因：原来是一列石块，横向偏移独立随机、左右不交替，高度图上就是一条断开的窄带，和梁很像，技能调用容易和梁混淆（用户 12-14）。`sets/g1_main/v9` 的 9 条踏石片段（Stage 1 / 2 的地形）全部左右交替，两列中心距约 0.28 m（0.24–0.33）；多数是 Ø0.20 m 圆柱，也有 0.22 m 方桩和 0.24–0.28 m 木桩；沿前进方向步距 0.18–0.56 m，有等距、逐渐变小、逐渐变大、长短交替、中间最长几种；顶面全部和地面齐平；每条 5–6 块。新地形的各级参数都按这个范围取，数据片段大致对应：L0–2 ≈ posts_equal / closing，L3–5 ≈ alternate_14_48 / expanded / stretch，L6–7 ≈ alternate_12_36，L8–9 ≈ close_32_24_16_8 / stakes。高低差和第 7 块是用户要求加的，超出数据范围。
- 开关 / 默认：没有开关，旧的单列版本不保留。之前 eval_goal 的 stepping_stones 成绩不能和改后的直接比。
- 验证：`check_goal_terrains` OK（在格子内、出生点 / 目标在表面上、能走到、pitch 随等级单调）；各级俯视预览在本地 `logs/terrain_preview/stepping_stones_staggered_20261214.png`。
- 实验效果：待补。

### 2026-12-13

#### 梯子摔倒终止 ACP_S3_LADDER_FALL（f412cc1）
- 现象：S3LADW-EO75 梯子 L0–L2 评测（`eval/s2exp_g1/s3ladw_ladder_decay`）m1000 .25/.25/.17、m2000 .03、m3000 / m4000 0，摔倒终止 0；m3000 视频 4 条里 3 条从梯子上往后摔，躺在梯子底下直到 20 s 超时。
- 原因：`build_ladder` 是 `foot=False`，`goal_fall` 只看骨盆低于地面 − 0.25 m，倾斜 / 离地高度不查，摔下来不终止；地形自适应把梯子 env 从 13 % 推到 37 %，replay 里塞满躺在地上的回合。
- 改动：`GoalTile.fall_floor`：骨盆低于 tile 地面 + 这个高度就算 `goal_fall`（env 的 `goal_mdp.goal_fall` 和 imagination 的 `goal_termination` 软 / 硬都改）。梯子默认 0.45 m（G1 梯子 / 攀爬片段骨盆最低 0.68 m）；`ACP_S3_LADDER_FALL=0` 恢复。
- 验证：`check_stage3` goal fall 0/85 不一致；S3LADW m3000 用新代码评梯子 L0：fall .517（原 0）。

#### planner replay 从存档恢复 planner_replay_init（56606fc；g1_scan_reconstract 合并 13c9513）
- 改动：`planner_replay_init`（默认空=关）：learn 开始、warmup 之前，把 `save_replays_on_finish` 存的 `replay_<it>_planner.pt`（参考 ring、plain ring、goal tile）装进空的 planner replay；要求数据集（组、片段）和 plan-B 标签开关一致。`save_replays` 现在也存每个 ring 的写指针，恢复后接着原来的覆盖顺序（旧存档没有指针：满 ring 从 0 开始覆盖）。burst 计数（`burst_pending`）不存，从 0 开始。
- 原因：用户 12-13：S3 续训超过原预算时不要把 planner replay 清空重攒（SCAN-G1 S3-c 到 5000 时约 36 万条，3500 多 iter 才攒起来）；S3 也可以从 S2 的 replay 起步。
- 限制：S2 的转移 replay 字段和 S3 不同（S3 多 `tile`、`contact_prev`、`stumble`、`frz_sv` 和 goal env 掩码），不能用 `transition_replay_init` 装进 S3；只有同阶段续训能恢复转移 replay。
- 验证：离线把 S3C-G1 的 replay_5000_planner（287637 参考 + 84133 goal）和 SCAN S2 的 replay_10000_planner（340000 参考，command 标签）装回，条数一致、能采样；冒烟（`runs/instinctmj/debug/20261213_replay_init/smoke.sh`，5090D-17 GPU0）：SCAN S2 m10000 + S2 planner replay 起 S3 10 iter，再从 model_10 带两种 replay 续训到 15，SMOKE_OK。

#### 周期 planner burst + replay 存档（9c19bec）
- 改动：`planner_burst_period`（默认 0 关）：planner 除了每 period 次迭代一次 `planner_burst_steps` 步的 burst 之外冻结，第一次在 `planner_update_start_iter` + period（先控制器、后规划器），batch 从整个 planner replay 抽（加 `planner_pretrain_frac` 的预训练 replay）；给 S2 用（S2 没有 goal tile，原来的 burst 触发不了）。`save_replays_on_finish`：learn 结束（或 SIGTERM）时存转移 replay（`replay_<it>_transitions.pt`，2048 env 约 3.4 GB）和 planner replay（`replay_<it>_planner.pt`，参考分区是 `load_saved_replay` 格式，可直接当 `planner_pretrain_replay`）；`transition_replay_init`：从存档恢复转移 replay。
- 验证：从 EO75 S2 m7000 冒烟（period 10、steps 20、command 标签、25 % 预训练 replay），7019 / 7029 burst，7030 存档，第二段从存档恢复两种 replay 训到 7035。

#### 梯子在 S3 一开始掉的分析（12-13，不改代码）
- EO75 S2 自己的检查点梯子 L0 就大起大落：m1000 .34、2000 .68、3000 .27、4000 .58、5000 .19、6000 .10、7000 .02、8000 .38、9000 .28、10000 .56–.67。奖励退火（3000–7000）里一路掉到 eta_rew = 1 时的 .02，之后的固定阶段又慢慢回升；S3 是从回升中的高点开始的。
- 交换实验（`eval/s2exp_g1/s3ladw_ladder_decay/swap`）：S2 控制器 + S3 m250 planner .18，S3 m250 控制器 + S2 planner .10；只换归一化器（`.../norm`）不是原因，是 actor 权重。
- S3INIT A/B（`eval/s2exp_g1/s3init_ab`，250 iter × 2 seed）：原设置 .18/.03、S3 用 S2 预训练 planner replay .10/.07、先用 S2 策略填满转移 replay（warmup_steps 1000）0/.03、两个都加 .20/0：都挡不住。
- 同事 PartyMimic 一直用 hindsight 标签（参考 / goal 回合都是），没比较过标签来源；他 S3 全程冻结 planner 也只是减慢手部动作的丢失。

### 2026-12-12

#### 扫描三个开关改为默认开（本提交，分支 g1_scan_reconstract）
- 改动：`ACP_SCAN_POOL` / `ACP_SCAN_NOISE` / `ACP_SCAN_OCCLUSION` 不设时默认 `max` / `struct` / `head`（参数取 f81015d 的默认值）；设 `0` / `off` 关掉其中一个。同时把 `acp_origin_reconstruct_g1` 最新的提交合进来（87ff67a，EO75 开关成为默认：`ACP_PLANB` 开、`ACP_LABEL_KEEP` 开、Stage 2 `eta_obs_max` 0.75）。
- 原因：用户 12-12 要求。
- 开关 / 默认：三个都默认开。12-12 之前的 checkpoint 都是用单射线扫描训的，评测或续训这些 run 时要把三个都设成 `off`，否则输入的扫描分布会变（加载时会打 `[scan] WARNING`）。主仓库 / 其他分支没有这些开关，不受影响。
- 验证（5090D-17 GPU1，不设任何 ACP_SCAN_* / ACP_PLANB 变量）：解析：不设变量时三项全开，单独设 off 只关一项，三项都设 off 时为 None；check_scan_model（只设 ACP_SCAN_NOISE=off，planner 走宽扫描）：critic / tracker / planner 都没有格子差超过 1 cm（最大 5.1e-5 m），遮挡掩码不一致 0 %，被遮挡 0.70 %，被抬高 2 cm 以上 1.35 %；三阶段冒烟（S1 20 / S2 40 / S3 60 轮，全用默认值）SMOKE_OK，加载旧的 planner_w1 时打了 [scan] WARNING。
- 实验效果：待补。

#### 高度扫描：每格取最高 + 结构化噪声 + 遮挡空洞（本提交，分支 g1_scan_reconstract）
- 改动：按 `logs/plans/scan_maxpool_noise_occlusion_12_12.md` 实现第 3.1–3.3 节，三个开关，默认全关：
  - `ACP_SCAN_POOL=max[:k[:span]]`：每格打 k × k 条子射线（默认 3 × 3，span 0.067 m），取最高的击中点。三套 env 扫描（`height_scanner`、`pi_scanner`、`critic_height_scanner`）都生效，想象里的 `ExactHeightScanner`（planner / tracker 扫描、critic 和 world model 的宽扫描）也同样生效。传感器输出仍然每格一个值，网络输入的形状不变。平局（高度差 1 mm 以内）选最靠近格子中心的子射线，env 和想象选到的是同一条。
  - `ACP_SCAN_NOISE=struct[:z_sigma,tau,edge_p,drop_p]`（默认 0.02, 0.5, 0.1, 0.02）：只加在 actor / planner 扫描上，在原有的逐格噪声之外再加三种：整帧 z 偏移（AR(1)，0.5 s 时间常数）、边缘抖动（3 × 3 邻域高差 > 0.1 m 的格子按概率取随机邻格的值）、随机空洞。想象里没有状态，整帧偏移每步按平稳分布重新抽。
  - `ACP_SCAN_OCCLUSION=head[:x,y,z[,range]]`（默认虚拟传感器在估计骨盆 yaw 系的 (0.05, 0, 0.5)，量程 5 m）：从传感器向每格的最高点打一条射线，在到达前 3 cm 以上被挡住、或者超出量程，这一格就是空洞。空洞（包括噪声产生的随机空洞）的填法：3 × 3 邻域多数可见时取可见邻格的最高值，否则取骨盆所在格的值。critic 和 world model 只做"每格取最高"，不加噪声和遮挡。
  - 同一步里 tracker 和 planner 读同一个传感器时，看到的是同一张图（结果按 sense 缓存）。
  - 开关写在传感器 cfg 里（会记进 `params/env.yaml`），开着时也写进 checkpoint 的 `planb.config()["scan"]`。加载扫描设置不同的 checkpoint 或 planner 时打警告；用别的扫描设置采的预训练数据，`check_labels` 直接报错（存下来的扫描点不一样）。
  - 加载没有 `.planb.json` 的旧 planner 时也打扫描警告。
  - 新增 `scripts/acp/check_scan_model.py`：同一批位姿下比较 env 和想象的扫描、遮挡掩码，统计被抬高 / 被遮挡的格子，测耗时。
- 原因：梯子横杆 4 cm 宽，竖直单射线只有约 1/4 能打中，planner 的脚落点约一半落在梯子下面的地面上（计划第 1.2 节）。另外真机用的是建图结果，不是精确的射线投射（第 1.3 节）。
- 开关 / 默认：上面三个环境变量，默认全关；全关时和改动前逐位一致（check_scan_model 全关时 env 和想象的最大差 2.4e-7，和以前一样）。还没实现：计划第 3.4 节"planner 点坐标用击中点 xy"、第 3.3 节第二版的跨帧地图、第 3.5 节的预计算地图。
- 验证（5090D-17 GPU1，G1 数据 v9，64 env × 8 组随机位姿 = 95744 格）：
  - env 和想象逐点对照（关噪声）：只开 POOL、只开 OCC、POOL+OCC、POOL+OCC+`ACP_PLANB=1`（planner 用宽扫描）四种情况下，critic / tracker / planner 扫描都没有格子差超过 1 cm（最大 2.8e-5 m），遮挡掩码不一致 0 %。第一版没有平局规则时 POOL+OCC 有 0.037 % 的掩码不一致（平地上 argmin 选到了不同的子射线）。
  - 随机位姿下：被抬高 2 cm 以上的格子约 1–1.6 %，被遮挡的格子约 0.4–0.9 %。
  - 耗时：64 env 的 `sim.sense()` 从 5.6 ms 到 7.0–7.4 ms（三个都开）。想象里 `actor_scans` 在 B=4096 时从 1.9 ms 到 4.9 ms（POOL+OCC）。边缘抖动改用切片实现后，开噪声多出约 0.4 ms（原来用 `F.unfold` 要 17 ms）。
  - `edge_jitter` 用 `F.pad(mode="replicate")` 时，torch.compile（inductor）会报错，已经改成手工拼边，编译测试（静态和动态形状）都通过。
  - 三阶段冒烟（`ACP_PLANB=1` + 三个开关全开）：S1 20 轮 → S2 40 轮（planner_w1，压缩的 eta 日程）→ S3 60 轮全部跑完（SMOKE_OK）：compile 和 CUDA graph 下的想象路径能跑，`params/env.yaml` 记下了三套传感器的新字段。S3 0.79 it/s，冒烟没有做同配置的关开关对照，训练速度的影响等正式 run 再量。脚本 `/data/miku/runs/instinctmj/debug/20261212_scan_smoke/smoke.sh`。
- 实验效果：待补（下一步按计划第 6 节：先画梯子 / gap / 梅花桩上的新旧扫描图，统计梯下地面点比例；再用 S1 m50000 做零样本参考跟踪评测）。
#### 独木桥 / 梅花桩靠速度混过去：脚恢复踩偏扣分、脚落点 miss、限速 0.8（95920f4；分析脚本 3a619c3）
- 现象（用户 12-12）：beam / stepping_stones 靠加速冲过去，不靠准确落点，训练越久越明显。`scripts/acp/foot_precision.py`（S3ADAPT-EO75，64 回合/格，结果 `runs/instinctmj/eval/foot_precision/s3adapt_eo75`）：过障速度 m1000 0.66 m/s → m3000 约 1.3 → m8000 约 1.7 m/s，beam 上落脚 15 → 8 步，脚到 planner 目标中位 0.19–0.27 m（stones L0 石头边长 0.28 m）。
- 原因：`ACP_S3_LABEL_NONEG`（2c033c5，本来为手）作用在 9 个接触体上，脚踩在 planner 目标外也从 -1 变 0；`move2goal` 在 beam / stones 上的速度上限是 2.0 m/s。
- 改动（用户 12-12 定）：① `LABEL_NONEG` 只对手和肘，脚 / 膝 / 骨盆踩偏恢复 -1；② `ACP_S3_FOOT_MISS`（S3 默认开，记在 `commanded_contact_miss` 的参数 `foot_miss` 里，旧 run 不受影响）：gap / beam / stepping_stones / stairs_up / stairs_down（`GoalTile.foot_miss`）上，脚着地那一步离冻结的 planner 落点超过 0.1 m（脚底表面距离，sigmoid 软阈值 1 cm）算一次 miss，和手的 miss 同一项、同一罚分（`ACP_S3_MISS` 5）；每回合第一步不算；日志 `goal/foot_landings`；③ beam / stepping_stones 的 `v_max` 0.8。
- 验证：单元测试（脚 5 cm 0.007 次、30 cm 1 次、没落地 0；手踩偏 0、脚踩偏负）；从 S3ADAPT m8000 冒烟 40 iter 正常，goal 的 `commanded_contact_label` 0.048 → 约 0.01；`check_stage3` 三项 FAIL 在 751788b 上同样存在。
- 实验效果：待补（S3FOOT-EO75）。

#### 梯子：出生点 / 目标点放到中线上、正对梯子；横杆 3.0 m、平台 5.0 m 宽（b746ce9）
- 改动：`build_ladder` 的出生点和目标点 y 都放在梯子中线 ±0.05 m（`LINE_Y_JITTER`），出生 / 目标朝向 = 正对梯子 ±0.05 rad（`LINE_YAW_RANGE`）；横杆长 `LADDER_RUNG_LENGTH` 1.5 → 3.0 m，平台宽 `LADDER_PLATFORM_WIDTH` 2.4 → 5.0 m。倾角、横杆间距、第一根横杆、各级高度都不变。
- 原因：用户 12-12 在渲染里看到起点 → 终点的连线相对梯子是斜的。9aa5571 只修了过坑的地形，梯子还是 y 各自 ±0.8 m 独立抽、朝向 ±0.4 rad，L0 上连线最多偏离梯子法线约 18°。加宽是用户要求（斜着或偏一点上梯时手脚不会踩出横杆两端）。
- 开关 / 默认：没有开关（bug fix + 用户定的几何），之后所有 S3 run 都用。复现之前的 run 用之前的提交。
- 验证：`check_goal_terrains` 190 个 tile 全部通过。`check_stage3 --task Instinct-ACP-Stage3-RP1-v1`：参考 tile 和训练场不重叠 OK；梯子子目标课程项在默认关时报 FAIL（e5dd767 起课程默认关，检查脚本按开着写），设 `ACP_S3_LADDER_GOAL=1` 通过；retention / 课程重置两项在改动前的 e5dd767 上同样 FAIL（检查脚本没跟上地形自适应和 20 s 回合），不是本次引入。
- 实验效果：待补（S3LADW-EO75）。

#### 梯子子目标课程 ACP_S3_LADDER_GOAL 默认关（本提交）
- 改动：`goal.py` 的 `ladder_goal_enabled()` 在变量没设时返回 False。Stage 3 梯子的训练目标一律是平台上的终点，和 eval 一样。
- 原因：S3 里 goal-ladder 在头 1000 iter 塌掉。课程开着时 ladder 的 success_ema 一直约 0，所有梯子 goal env 的目标都钉在最低子目标（梯子中线上 0.99 m 的一个点，没有参考片段在那里结束），渲染里 m1000 的策略往平台边扑，不再一级一级爬。
- 开关 / 默认：`ACP_S3_LADDER_GOAL` 默认关；`on` / `1` 恢复子目标课程（12-12 之前启动的 run 都是开着的，复现它们要设 `ACP_S3_LADDER_GOAL=1`）。
- 验证：LGOAL A/B（12-12，5090D-17 GPU0 / GPU2，代码 f5ef24e，从 EO75 S2 m10000 起跑 1000 iter，只差这个开关；eval ladder L0/L1/L2，平台终点，每级 100 个 episode，20 s）：S2 起点 34/21/3 %；开：m250 17/9/4，m500 14/3/0，m750 1/2/0，m1000 1/1/4；关：m250 0/0/0，m500 9/3/1，m750 9/10/5，m1000 22/9/10。单个 seed。结果在 `runs/instinctmj/eval/s2exp_g1/lgoal_ab`。
- 实验效果：待补（新的 S3 run 见训练记录）。

### 2026-12-11

#### Stage 3 的 reset bins 用片段权重先验 return_clip_weights=True（本提交）
- 改动：`RP1AcpStage3RunnerCfg.return_clip_weights = True`，和 RP1 的 Stage 1 / 2 一样，S3 参考 env 的 reset bins 先验按元数据片段权重 × 时长。
- 原因：f5ffdac 让 S3 参考 env 用 bins 起步后，S3 配置继承了默认的 False（先验按每个 1 s bin 均匀）：v9 里 gaps 占 44.6 %（权重先验 9.4 %），梯子 10.3 %（16.8 %），独木桥 / 起身 / 楼梯各少一半左右。用户 12-12 要求和 S2 一致。
- 开关 / 默认：`--agent.return-clip-weights`（S3 默认 True）。
- 验证：S3 启动日志打印 `[bins] clip-weight prior (weight x length), base share by source: ...`，和 S2 一致。

#### Stage 3 参考 env 改用 reset bins 起步（本提交）
- 改动：S3 参考 env 的回合起点从片段开头（phase 0，`mode="start"`）改成和 S2 一样的 reset bins（`ReturnBins`：片段任意位置起步，回报低的 bin 多练，按片段权重的先验）。bins 只用参考 env 的步更新 V_b（`ReturnBins.env_mask = ~is_goal`），G_max 只算参考目标（`ACPStage3MDP.max_step_reward`，不含目标项），env 奖励按 planner 目标同步后喂给 bins（S3 现在会算 env 奖励，慢约 8 %）。
- 原因：用户 12-11。S2EXP-G1 的 S3（frozen6k / frozen6k-paperdc）梯子归零，planner 冻结也一样：同一个 S2 m6000 controller，在 S2 里梯子参考回合终止 0.52、跑完片段 0.45；S3 第 20 轮终止 0.90、跑完 0.07（基本在爬之前就因骨盆高度偏离终止）。爬梯阶段几乎采不到，controller 把它忘了：用参考接触目标跟踪梯子片段，成功率 m6000 1.0 → S3 m1000 0.56 → m3000 起全 0。
- 开关 / 默认：`ACP_S3_REF_START`（默认 `bins`；`start` = 论文的 phase 0）。
- 验证：check_stage3 全部 OK；从 S2EXP-G1 frozen m6000 冒烟 300 轮（planner 冻结）：`[bins] ... 1024 envs, G_max 28.0`，梯子参考回合终止 0.51–0.66（phase 0 时 0.85–0.95），1.01 it/s，5090D-17 GPU7。

#### 电机扭矩-速度曲线 ACP_DC_MOTOR 默认开（本提交）
- 改动：`ACP_DC_MOTOR` 不设时默认开（G1 的 PD 执行器带 DC 电机扭矩-速度曲线，参数来自 WBC-AGILE，ceadae3）；`ACP_DC_MOTOR=0` 回到固定力矩上限的旧执行器。所有用 G1 执行器的任务（S1 / S2 / S3）都受影响。
- 原因：用户 12-11 要求。
- 开关 / 默认：`ACP_DC_MOTOR`（默认开）。之前的 run 都没有电机曲线，续训旧 run 要和原来一致时设 `ACP_DC_MOTOR=0`；直接在主仓库续训、靠默认值的 run 会换成新执行器。
- 验证：check_stage3 默认值下（电机曲线开）全部 OK，5090D-17 GPU1；torque_limits 的 env 与想象对照有差（max gap 2.6e-2，关电机曲线时为 0）：想象里还按固定力矩上限算，权重 -0.001，影响很小，ceadae3 起就有。

#### Stage 3：move2goal 回到论文的门控，qd_excess 默认开（本提交）
- 改动：`move2goal` 的 g_v 从速度线性奖励 `clip(v_toward / min(1.0, v_max), 0, 1)`（953fc25）改回论文的 `1[v_toward > 0.1]`（仍然保留超过 v_max 不给分），env 项和 `ACPStage3MDP.goal_terms` 同时改；`ACP_S3_QDX` 不设时默认 `10,8`（LX10），`ACP_S3_QDX=0` 关闭。planner 冻结**不是**默认，要冻结就传 `--agent.planner-update-start-iter 1000000000`。
- 原因：用户 12-11：S3 在平地上也走得很快。速度线性奖励要到 1 m/s 才拿满分，1–2 m/s 都不罚，`goal_progress` 也按速度给分；关节速度由 qd_excess 管（12-10/11 的 SPD 对比里 LX10 最好：超限步 1 % → 0.03 %，膝 p99 20 → 11 rad/s，box_ascent / climb_over 等级基本保住）。
- 开关 / 默认：没有 move2goal 的开关；`ACP_S3_QDX`（默认 10,8）。改动后的 S3 和之前的比较 move2goal 数值、行走速度时注意。直接在主仓库跑、靠默认值的 S3（如 burst-dc）崩溃续训时会用上新的奖励。
- 验证：check_stage3 全部 OK（move2goal 门控、env 与解析式对照 move2goal / qd_excess 误差 0），5090D-17 GPU1。

### 2026-12-09

#### 删掉 rl/acp 里残留的抓握代码（3644071）
- 改动：`9a83d05` 删了抓握功能本身，但 `rl/acp` 里按 `self.grip` / `dims.grasp_dims` / `dims.grip_dims` 分支的代码留着，这些条件永远为假（其中两处还引用已经不存在的 `GRIP_CTX_DIM`）。删掉：`AcpDims.grasp_dims` / `grip_dims` / `grip`、`GRIP_OBS_DIM`、`ACPMDP.grasp_obs` 和 `policy_obs` 的 grasp 参数、`ACPMDP.reward` / `Stage3MDP.reward_mixed` 的 `held` 参数；runner 的 grip buffer、世界模型 context、想象里的抓握状态、grasp 日志、`pad_state_dict` 和 `load` 里的抓握检查、ONNX 图里观测末尾的抓握段。
- 原因：用户要求清掉残留（代码里还写着 `ACP_GRASP=policy`，容易被当成现役开关）。
- 开关 / 默认：无。数据脚本里的 grip / grasp（梯子数据处理里手握横杆的含义）和 DH116S 资源文件不动。
- 验证：pyflakes 没有新问题（原来的两处 `GRIP_CTX_DIM` 未定义消失）。5090D-17 GPU0、g1_main/v7、256 env：Stage 2 从 ACP-Restruct-G1 S1 model_30000 + planner_w2（eta_obs 从 0、eta_rew 从 1 开始）跑 4 次迭代，经过 policy graph 模式 1 和 2；Stage 3 从它跑 3 次迭代；都正常存盘。
- 实验效果：不改变任何数值。

### 2026-12-08（G1 数据集 v3–v7；Stage 3 梁宽、梯子坡度）
- 数据集（都在 5090D-17 `datasets/instinctmj/sets/g1_main/`，构建脚本在 `scripts/acp/builds/g1_main/vN/`，用户在对话中逐版确认）：
  - v3：清空 `stairs` 45 段（BEI / DB / stairs__stairs_up）的膝盖接触标签（法向 97 % 水平，膝盖撞台阶立面）。构建脚本在 `acp_origin_reconstruct`（93c81be）。已退役。
  - v4：`stairs` 只留 BONES-SEED 的 12 段，权重按类重缩放保持时长占比（e7a9d38 / 6ce55ba）。已退役。
  - v5：climbing 只留 `climb_*` + `forward_walk*`（13 段），balance_beams 只留 beam_01/02/03，stepping_stones 去掉 v2 Stage 1 成功率为 0 的 31 段（剩 29），去掉 steps 和 walking_running；共 120 段（3d8d2d6）。
  - v6：ladder 只留 model_30000 重跑（每段 8 回合）中有严格成功的 7 段（46/48/52/55/58 度和两段 topout，46–58 度），去掉 62/65/68 度三段；共 117 段（构建脚本 68b330f 在 `acp_origin_reconstruct`）。
  - v7：balance_beams = beam_01/02/03/06（06 从 v2 拷回），4 条梁的 geoms 宽度都改成 0.17 m（原 0.111–0.166 m），`.obj` 按 geoms 重建，参考脚接触点离中线最远 0.083 m；共 118 段（ebf6a62）。`MOTION_FOLDER` = v7（66508ba）。
  - 删减和权重规则：被删减的类别里，保留片段的权重 × (删前秒数 / 删后秒数)，各类时长占比不变（权重 = 占比 / 该类秒数）。
- Stage 3（`goal_terrains.py`）：梁宽第 0 → 9 级 0.215 → 0.17 m，每级 0.5 cm（`BEAM_WIDTH_HARDEST`、`BEAM_WIDTH_STEP`，c13bb9e，原 0.30 → 0.12 m）；梯子所有级别 50 度（`LADDER_INCLINATION_DEG`，3ca7ab3，原 54），平台高度 1.18 → 2.90 m，最低子目标 0.99 m。`check_goal_terrains` 通过。

### 2026-12-08（宽扫描 / 逐关节奖励 / exact scan 补射）

#### 宽视野跟踪扫描 ACP_PI_SCAN=wide + 逐关节的关节角奖励 ACP_JOINT_REWARD=per_joint（d59f261）
- 改动：
  - 策略的高度扫描从论文的 9×7（前 0.4 m、±0.3 m）改成 17×11、0.1 m 间距、x ∈ [-0.4, 1.2] m、y ∈ [-0.5, 0.5] m（同 yzq PartyMimic `--pi_scan wide`）。env 里是单独的 `pi_scanner`（规划器网格前移 0.4 m），里程计误差和 `height_scanner` 同一份（`randomize_odometry` 的 `mirror_sensors`）；想象里 `ACPMDP.pi_scan` 按同一组点精确射线。策略观测的扫描段 63 → 187 维（`AcpDims.scan_dims`）。
  - `track_joint_pos` 从 exp(-Σ_j e_j² / 2.0²) 改成 mean_j exp(-e_j² / σ²)，σ = 0.25 rad，权重仍是 2.5。
- 原因：g1_acp_v2_s1 Stage 1 抬不上台阶 / 箱子：跑跳上箱子的片段，落到箱顶的接触目标在摆腿期只有约 22 % 时间在 0.8 m 可见范围内，9×7 扫描也看不到前面的台阶。关节角奖励原写法很松（误差总和 σ = 2，现在中位误差下已拿到 74 % 满分，每个关节的梯度约 0.06），用户要求每个关节都约束得更紧。σ = 0.25 在 v2 Stage 1 的回放误差下得 0.63 满分（楼梯 0.54），不会没有信号。
- 开关 / 默认：`ACP_PI_SCAN=wide|scan`（默认 wide）；`ACP_JOINT_REWARD=per_joint|paper`（默认 per_joint），`ACP_JOINT_SIGMA` 覆盖 σ。**这个提交之前的检查点（含 g1_acp_v2_s1）要加 `ACP_PI_SCAN=scan ACP_JOINT_REWARD=paper` 才能评测 / 续训。** 宽扫描不在规划器观测里，`policy_graph`（规划器在环的 ONNX 导出）在 wide 下报 NotImplementedError。
- 验证（5090D-17 GPU0）：网格点和想象的偏移一致（6e-8）；`check_imagination_obs --task Instinct-ACP-Track-RP1-v1`（teacher forcing）宽扫描 env 与想象均值误差 8.3e-4，>5 cm 的格子 0.014 %（论文扫描同口径 0.016 %），其他观测项 ≤ 4e-6；`train_pipeline.sh --iters "20 5 5"`（数据 v5）三个阶段都跑通。
- 实验效果：待补。

#### exact scan 在所有地形上补射漏掉的射线（4037700）
- 改动：`ExactHeightScanner` 对没打中的射线按 `retry_shift` 偏移再打一次，原来只在含网格的地形上做，现在总是做（同 env 的 `PelvisRayCastSensor`）；偏移用预先建好的 `retry_shift3`（Stage 2 的 CUDA graph 捕获里不能有主机到设备的拷贝）。
- 原因：G1 数据的地形全是盒子和圆柱，约 0.5 % 的射线（落在盒子共用的边上）env 打中、想象漏掉，影响想象里的规划器 / critic / 世界模型扫描。宽扫描的观测核对时发现（想象独有的漏打 6436 格，都在机器人前方）。
- 开关 / 默认：无，总是开。`acp_origin_reconstruct` 上的同一段代码也有这个问题，没有改。
- 验证：同一批射线 env 与想象 47872 条全部一致（修之前 223–231 条不同）；宽扫描想象独有的漏打 6436 → 5。

### 2026-12-07

#### G1 训练集 v2 加梯子 + Stage 3 加回按 G1 数据设计的梯子地形（本提交）
- 原因：用户 12-07：梯子数据已经修好（接触标注 14:26 重标、`ladder_60__variety_tilt4_115010` 删除），补进训练集和 Stage 3；不做短训练。
- 改动：
  - 数据集 `acp_origin_reconstruct_g1_v2`（5090D-17）：v1 的 8 类 + `ladder_climbing`（10 段），比例 1 : 1.5 : 1 : 2 : 1.2 : 2 : 1.5 : 0.5 : 2.5，295 段、285 地形，梯子时长占比 18.9 %（详见 `docs/datasets/g1_mix.md`）。`MOTION_FOLDER` 改成 v2。
  - `ARENA_TYPES` 加回 `ladder`（共 10 种）。梯子按 G1 数据重新设计：倾角 65° → 54°（数据 46–68°，中位 53.5°），横档间距 0.26 → 0.25 m，最低一档 0.17 → 0.22 m，横档长 0.80 → 1.50 m，去掉扶手（数据没有，手抓横档），平台和最高一档齐平、紧贴其后 0.02 m（原来平台比最高一档高一个间距、扶手伸出平台 1 m）。每级还是只差横档数（6 → 15 根），平台高 1.23 → 3.05 m。
  - 梯子子目标课程的最低高度 `LADDER_GOAL_MIN_RUNGS` 4 → 5 根（1.03 m），高于 box_ascent 0.85 m 和 climb_over 0.95 m，不爬梯子够不着。
  - `check_goal_terrains.py` 的梯子断言改成新的平台约定。
- 开关 / 默认：没有新开关；`ACP_S3_LADDER_GOAL` 照旧控制梯子子目标课程。
- 验证（5090D-17，worktree `/data/miku/work/InstinctMJ-g1-s3`）：
  - `check_goal_terrains`：190 个 tile 全部通过，梯子 10 级平台 1.231 → 3.052 m。
  - `check_stage3`（GPU1，64 envs，v2 数据集）：训练场 100 个 tile 和 285 个参考 tile 不重叠，射线高度误差 3.6e-15 m，出生 / 目标点在表面上；梯子子目标随 success_ema 单调、最低 1.03 m、低于满高；高度图 95 % 误差 0（梯子 2.3 % 的点 > 5 cm，在横档边缘）；奖励公式、getup g_z、20 次跌倒终止 0 处不符；课程升降级、保留回放 0 处不符，全部 OK。
  - 按用户要求不做短训练。
- 实验效果：待补。

#### G1 训练集 acp_origin_reconstruct_g1_v1 + Stage 3 训练场按数据的地形重新设计（f15c6d4、0a5e150）
- 原因：用户 12-07 要求从 G1 动作库（miku_01_g1 = ACP G1 包）挑 8 类（stairs、climbing、steps、stepping_stones、gaps、balance_beams、ground_recovery、walking_running；梯子还在修，先不加）做训练集，按 stairs : climbing : steps : stepping_stones : gaps : balance_beams : recovery : walking_running = 1 : 1.5 : 1 : 2 : 1.2 : 2 : 1.5 : 0.5 的时长占比采样；Stage 3 地形按这些数据的地形重新设计，getup 加回。
- 改动：
  - `merge_datasets.py --categories 目录=占比,...`（f15c6d4）：只取这些类别目录，每类一个权重使时长占比等于给定占比，记录 `dataset` / `category`。
  - 数据集：5090D-17 `/data/miku/datasets/acp/acp_origin_reconstruct_g1_v1`，285 段、275 地形（详见 `docs/datasets/g1_mix.md`）。`MOTION_FOLDER` 改成它（原来是整包 `acp_motions_g1_parkour_v1`）。
  - `goal_terrains.ARENA_TYPES` 从 16 种换成 9 种：stairs_up / stairs_down、gap、beam、box_ascent / box_descent、stepping_stones（新，单排桩，替代成对石块）、climb_over（新，整宽高箱翻过去，替代 uneven_climb）、getup（加回）。platform、带墙楼梯、坡道、pallets、double_stones、discrete_platforms、uneven_climb、vault、ladder 不在训练场里（生成函数保留）。
  - 参数（第 0 级 → 第 9 级）：楼梯踏步高 0.10 → 0.20 m、踏面 0.30 → 0.16 m、6 → 11 级、宽 U(1.0, 1.8) m；沟宽 0.10 → 0.65 m、1 → 3 道；梁宽 0.30 → 0.12 m、长 2.5 → 4.0 m；上箱 0.15 → 0.85 m、下箱 0.15 → 0.90 m；翻箱高 0.40 → 0.95 m、深 U(0.7, 1.3) m；桩面 0.28 → 0.14 m、间距 0.35 → 0.70 m、5 → 8 根、横向 ±0.05 → ±0.15 m、高差 ±0 → ±0.10 m；起身后目标距离 0 → 2.5 m（不变）。
  - `check_goal_terrains.py` / `check_stage3.py` 适配新地形（按 `arena.types` 取名字）。
- 开关 / 默认：没有新开关。`GoalArenaCfg(types=...)` 可以换回旧地形组合；`ACP_DATASET` 可以覆盖数据集。
- 验证（5090D-17，worktree `/data/miku/work/InstinctMJ-g1-s3`）：
  - `check_goal_terrains`：190 个 tile 全部通过（几何在 tile 内、出生/目标点在表面上、可达、难度单调）。
  - `check_stage3`（GPU1，64 envs，新数据集 275 个参考 tile + 90 个训练场 tile）：训练场和参考地形不重叠、射线高度误差 3.6e-15 m、出生和目标点在表面上、高度图 95 % 误差 0、奖励公式和 env 一致、getup 的 g_z 正常、课程升降级 / 保留回放 0 处不符，全部 OK。
  - 三阶段短训练：待补。
- 实验效果：待补。

#### 新分支 `acp_origin_reconstruct_g1`：RP1 任务改用 G1 机器人和 G1 数据集，RP1 的训练设置保留（df2e3f8）
- 原因：用户 12-07 要求在 `acp_origin_reconstruct`（2f677ff，不含当时没提交的 `label_contacts.py` / `render_replay.py` 改动）的基础上新建分支，训练设置沿用 RP1 的，机器人和数据集换成 G1：PD 增益、默认姿态、关节、速度限制等机器人本身的配置都用 G1 的。
- 改动（只动了 `tasks/acp/config/rp1/acp_tracking_cfg.py`、`acp_stage3_cfg.py`；任务 ID 还是 `Instinct-ACP-*-RP1-v1`，实验名还是 `rp1Acp*`）：
  - 机器人换成 G1 任务的 `G1_CFG`：作者部署用的 PD 增益、G1 默认姿态、23 个受控关节（手腕焊死）、G1 的关节速度限制、G1 的 link 名（`robot_profile` = g1，躯干 `torso_link`，复位保护用 G1 的脚和手），参考运动学用 `ACP_G1_MJCF_PATH`。
  - 碰撞模型和 G1 v1 默认一样，用简化碰撞（`simplified_collision=True`，上身是解析胶囊/球，接受和网格标注的 sidecar 不一致）。
  - `MOTION_FOLDER` = `~/Datasets/acp/acp_motions_g1_parkour_v1`：ACP G1 23 自由度数据集（863 条、815 个地形、50 Hz，metadata 里没有 clip 权重，所以 runner 的按 clip 权重采样等于按时长均匀采样）。5090D-17 上这个路径是软链接，指向 `/data/miku/Unitree_G1_Parkour_Dataset/g1 datasets`。`ACP_DATASET` 照样可以覆盖它。
  - 保留的 RP1 训练设置：Stage 1/2 回合 26 s；`ACP_EVAL_TERMS` / `ACP_STAGE1_TERMS` 两套终止条件（Stage 1 用 PartyMimic 的，Stage 2 用评测失败集），Stage 3 的参考 env 也用评测终止；`foot_pos_too_far` 在骨盆系里比较；runner 的 `return_clip_weights=True`；PPO 基线任务。
- 开关 / 默认：没有新开关。想换回 RP1 机器人就切回 `acp_origin_reconstruct`。
- 验证（5090D-17，worktree `/data/miku/work/InstinctMJ-g1` @df2e3f8，env 从 4090-48-1 拷来）：
  - 构建配置（CPU）：Track / Stage2 / Stage3 / Play 四个 RP1 任务的 `robot_profile` 都是 g1，执行器（kp/kd/力矩上限）和默认姿态与 `G1_CFG` 完全一样，动作关节是 G1 的 `^(?!.*wrist).*$`；参考运动学是 G1 MJCF，跟踪 14 个 link；数据集 815 个地形 tile；回合时长分别是 26 / 26 / 120 / 120 s；Stage 1 的终止条件是 PartyMimic 那套，Stage 2/3 加了 `pelvis_fall`、`clip_end_xy_far`、`clip_end_z_far`；`foot_pos_too_far` 用 pelvis 系；`contact_violation` 和加质量用的都是 `torso_link`。三个阶段的 runner 都是 `return_clip_weights=True`。
  - 三阶段冒烟训练（GPU0，256 envs，每阶段 3 次迭代，`train_pipeline.sh --robot RP1 --iters "3 3 3"`）：三个阶段都正常跑完（exit 0，每个阶段都存了 model_1–3 / acp_state_1–3，Stage 3 从 Stage 2 的 model_3 接着训），actor 是 468 → 23。新数据集第一次跑 Stage 3 时，要先在 CPU 上算两张高度图（数据集地形和 arena 各一张，`load_or_build_heightmap`，缓存在 `~/.cache/instinct_mj/supermimic_heightmaps`，共 0.7 GB）。这一步在 5090D-17 上用了约 45 分钟（14:23–15:09），期间 GPU 空着，有了缓存之后就不用再算。冒烟测试的 Stage 1/2 和 Stage 3 的 import 都是在 df2e3f8 上做的，早于 f15c6d4 / 0a5e150。
  - 没做：没有正式训练，也没有评测。
- 实验效果：待补（还没有正式训练）。

### 2026-12-06

#### vaulting 很多手部接触漏标：`min_duration_hand` 太长 + 全程滑动段被当成拖拽丢弃（a5bda4e）
- 原因：排查 `parkour_rp1_v1` 的 vaulting 类为什么很多 clip 的 `left_hand`/`right_hand` 全程没有一帧 `contact_flag`。用 G1 原始数据集自带的接触标注做交叉验证，排除了是重定向问题；拆出 124 条真的"手全程没够近"（`never_close`，不是 bug），剩下 53 条是 `label_contacts.py` 两条规则太严导致的误丢：
  - `MIN_DURATION_HAND` 原来 0.08 s（50 Hz 下 4 帧），但快速的 vault 推手撑地可以只贴 2 帧；G1 原始标注里这类短接触大多保留。
  - `contact_segments()` 里"一段接触里一帧静止帧都没有就整段当拖拽丢弃"的规则：手撑地推离时可能全程贴着表面滑动（`min_dist < d_touch`）、从没有慢到 `v_max` 以下，这仍然是受力的滑动接触，不是被拖过地板。
- 改动：`src/instinct_mj/scripts/acp/label_contacts.py`
  - `MIN_DURATION_HAND`: 0.08 → 0.04 s。
  - `contact_segments()` 新增 `allow_drag` 参数（按 body 可传数组），`finish()` 里用已有的 `hand` 掩码传入——**只对手生效**，脚/膝/骨盆/肘仍是原来的严格规则（没有静止帧的段一律丢）。第一版实现没有按 body 区分，在 vaulting 的一条 clip 上已经改动了一段脚接触，发现后改成了按 body 可选，提交前的脚/其余 body 校验已确认和线上数据集逐帧一致。
- 开关 / 默认：无新开关，`allow_drag` 不是环境变量，由 `finish()` 固定按身体部位传（手 True，其余 False）。
- 验证（5090D-17，`/data/miku/scratch/zfix/InstinctMJ-labelfix`，从 `origin/acp_origin_reconstruct` 新建的独立 worktree，装了 CPU 版 torch + `~/rp1_resources/acp_rp1` 共享模型文件；绕开了 `instinct_mj.rl` 包 `__init__` 里拉取的 mjlab/instinct_rl 依赖，用 `importlib` 直接加载 `robot_profile.py`/`planner.py` 两个纯数据模块）：
  - 真实 `ContactLabeler.label()`（完整 kinematics 重放 + 地形 BVH 查询，`robot="rp1"`）跑了 vaulting 全部 140 条 clip，和线上数据集逐项对拍：
    - `extract()` 的 `min_dist`（9 body × 每条 clip）和线上完全一致（最大差 0），确认这次改动没碰 `extract()`。
    - 非手部的 4 个 body（脚/膝/骨盆/肘）在全部 140 条 clip 上 `contact_flag` 逐帧完全一致，确认改动没有扩散到 scope 之外。
    - 手部：vaulting 里原本全零的 177 个 `left_hand`/`right_hand` 通道，46 个恢复出接触（新增 363 帧），131 个仍为零（`never_close`，不受影响）；另有 20 个原本已有部分接触的手部通道又新恢复出一些段。恢复的 46/177 和改动前纯 numpy 干跑（复用已存的 `min_dist`/`contact_speed`/`contact_normal_w` 重算 flag）的预测完全一致。
  - 没做：把新的 `contact_flag` 写回真实的 `contacts.npz`（这次验证只调用了 `label()` 比对，没有落盘）；跑 vaulting 之外其他类别（目前改动理论上只影响有手部接触的地形，范围待和用户确认后再推）。
- 实验效果：vaulting 类全零的手部通道从 177 降到 131（46 个恢复，占全零通道的 26%，不影响另外 124 个真实 `never_close` 通道），脚/膝/骨盆/肘零改变。是否推到全量数据集（其他有手部接触的地形类别）待用户决定。

#### 默认分支改成 `acp_origin_reconstruct`
- 原因：用户 12-06 要求以后的改动默认都在 `acp_origin_reconstruct`（不带抓握的分支）上做。
- 改动：`CLAUDE.md`「分支和提交」和 `AGENTS.md` 的分支检查从 `acp_reconstruct` 改成 `acp_origin_reconstruct`；`acp_reconstruct` 只在用户明确要求时才提交。仓库外的 fleet 配置同步：`fleet/repos.txt` 里新机器 clone 的分支 `acp-scan-soft` → `acp_origin_reconstruct`，`fleet/projects/InstinctMJ.conf` 的说明和 `Code/AGENTS.md` 的 InstinctMJ 分支说明一起改了（这几处原来还停在更早的 `acp-scan-soft`）。
- 开关 / 默认：无代码改动。
- 验证：grep 确认仓库和 fleet 里不再有把 `acp_reconstruct` / `acp-scan-soft` 当默认分支的说法（`memory` 和本文件里的历史记录保留原样）。

#### Stage 3 目标回合的机械功只算被标注的那一段（到 0.2 m 之前）（d7a861b；提交说明里的 f41b42d、a8ace1e 是本地重放前的哈希，对应 d7a861b、a90c6b5，换行修正在 dd7acb8）
- 原因：目标分区按质量淘汰（每个"地形类型 × 级别"分区存满 `planner_tile_capacity` 后，先删质量值 = 正机械功 / max(初始水平距离, 0.5 m) 最大的回合）。存进回放、做标注的只是第一次进入目标 0.2 m 之前的那一段（`Episode.segment`，`GOAL_TRUNCATE_DIST`），但 `EpisodeRecorder` 的 `work` 原来整回合累加：goal env 只因超时或摔倒结束，到了目标后会一直站到 15 s 超时，站立的正功也算进去。越早到的回合站得越久、质量值越大，反而越先被淘汰，和"保留又省力又成功的回合"相反；打分的范围和存进去的数据也对不上。
- 改动：`rl/acp/stage2.py` 的 `EpisodeRecorder.step`：`work` 只在 `near_idx < 0`（这一步之前还没进入 0.2 m）时累加。`near_idx` 在同一步里先更新，所以到达 0.2 m 的那一步和之后的站立都不算，正好是 `segment()` 的 `[:near_idx]`。只到过 0.2–0.5 m（也算成功、`near_idx` 一直是 −1）的回合整段存、整段算功，不变。参考 env 不算功，不变。
- 开关 / 默认：无开关，默认即新行为（统计口径的修正）。分区容量（2000）、淘汰和采样规则都没改。
- 验证（4090-48-4，`/data/miku/work/InstinctMJ-origin-s2work`，从 `origin/acp_origin_reconstruct` 20a9ffa 新建的 worktree，CPU）：
  - 单测（假数据，3 个 env × 12 步，每步功 1）：env 0 第 5 步进入 0.2 m 后站到第 11 步，新代码 `work` = 5 = 标注段长度；旧代码同一测试 `work` = 12，断言失败。env 1 只到 0.4 m：`work` = 12 = 整段。参考 env：0。下一回合 reset 后从 0 重新累加。`add_episodes` 正常入库（2 个 goal 回合，0 个被拒）。
  - `import instinct_mj.tasks` 和 `instinct_mj.rl.acp.stage3_runner` 通过（这也是 9a83d05 去掉抓握后第一次在服务器上真实 import 成功）。
  - 没做：Stage 3 训练冒烟（需要一个 24 维动作、不带抓握的 Stage 2 checkpoint），以及改动对目标分区内容 / 规划器的实际影响。
- 实验效果：待补（下次在这个分支上跑 Stage 3 时看 `goal_rejected` 比例和各分区的质量分布）。

#### 新建 `acp_origin_reconstruct` 分支，彻底移除手指/策略抓握（grasp/grip）功能（9a83d05）
- 原因：用户要求把 `acp_reconstruct` 分支里"有关抓握的配置和相关奖励"都删去，另建一个不含抓握机制的分支，`acp_reconstruct` 本身不动（两边都保留、都能 push 到 origin）。
- 改动：从 `acp_reconstruct` 的 tip 切出 `acp_origin_reconstruct`，在新分支上删掉整套抓握机制——外力抓握 `GraspCfg`、策略控制的 `PolicyGrasp`（`ACP_GRASP=policy`，当前默认）、DH116S 手指抓握 `FingerGrasp`，以及它们的配置开关（`ACP_GRASP`/`ACP_GRASP_BAR`/`ACP_GRASP_FORCE`/`ACP_GRASP_ENGAGE`/`ACP_GRASP_SOFT`/`ACP_GRIP_TAU`/`ACP_GRIP_EFFORT`）、奖励项（`track_grasp`、`grip_effort`）和世界模型里的接入（`rl/acp/grip.py` 的 `GripModel`、`grip_state`/`grasp_state` 观测）。
  - 整文件删除（专门为抓握写的代码，没有别的地方依赖）：`tasks/acp/grasp.py`、`rl/acp/grip.py`、`scripts/acp/build_rp1_dh116s.py`、`scripts/acp/{check_goal_grasp,check_policy_grasp,diag_wm_grasp,hand_reach_check}.py`、`scripts/acp/ladder/{finger_physics_test,grasp_trigger_rate,grasp_physics_test}.py`。
  - 改动但保留其余功能：`tasks/acp/{env,acp_env_cfg}.py`（`cfg.grasp` 字段和 `AcpRlEnv` 里构建/应用它的 hook）、`tasks/acp/config/rp1/{acp_tracking_cfg,acp_stage3_cfg}.py`（`rp1_grasp_cfg()` 和上面那些环境变量）、`tasks/acp/mdp/{observations,rewards,goal}.py`（`grip_state`/`grasp_state` 观测，`track_grasp`/`grip_effort` 奖励）、`assets/acp_rp1.py`（DH116S 手部 spec 构建函数）、`rl/acp/{config,motion,runner,stage3_mdp}.py`（去掉 `GripModel` 的 import 和构造；其余散落的 `if self.grip is not None` 分支本来就是按"没有抓握时退化成改之前的行为"写的，`self.grip` 现在永远是 `None`，这些分支天然永不进入，没有逐条手动摘除）、`scripts/acp/{replay_episodes,render_replay}.py`（`--grasp` 录制/画图选项）、`scripts/acp/ladder/mount_feasibility.py`（它的 `graspcap` 模式——这是唯一一个真的 `import` 了 `tasks/acp/grasp.py` 的梯子数据流水线脚本；其余用 `hand_grip.py` 给 v8 数据集做 DH116S 握持中心 IK 的 `ladder/*.py` 工具属于数据生成工具，不在"配置和奖励"范围内，没有动）。
- 开关 / 默认：无新开关；上面列的 `ACP_GRASP*` 环境变量全部不再存在（设了也没有代码读它们）。
- 验证：本地沙箱没有 torch / mjlab，`find src -name "*.py" | xargs python3 -m py_compile` 全量通过；全仓库 grep `grasp|GRASP|grip|GRIP|finger|dh116s` 逐条看过剩下的命中，确认都是注释/历史数据集 changelog，或者是已经被 `if self.grip is not None` / `getattr(env, "grasp", None)` 挡住、永远进不去的分支。**没有做真实 import 或训练验证**——下次在服务器上用这个分支之前，先 `python -c "import instinct_mj.tasks"`（或任意一个现有 check 脚本）确认能正常跑起来，有空的话再跑一小段 RP1 Stage 1 训练确认奖励/观测维度对得上。
- 实验效果：待补（还没有用这个分支跑过训练）。

### 2026-12-05

#### 梯子地形目标高度课程：level 0-1 的目标从梯顶降到一个仍需要爬的中间高度（未提交）
- 原因：Stage 3（`Instinct-ACP-Stage3-RP1-v1`）梯子地形的目标一直设在梯顶（level 0 约 2.36 m，`target_pos_w` = 梯顶高度 + `BASE_STAND_HEIGHT`），level 0 成功率约 4 %，`success_ema` 到不了晋级阈值，`level` 永远卡在 0；失败主要是 `base_pos_too_far` 和 `goal_time_out`。把"一次爬到梯顶"拆成几个可达的子目标。
- 改动：
  - `tasks/acp/goal_terrains.py`：新增 `LADDER_PLATFORM_X`（把 `build_ladder` 里原来的魔数 `x_t = 2.0` 换成具名常量，供外面复用，几何不变）；新增 `LADDER_GOAL_MIN_RUNGS = 4`、`LADDER_GOAL_MIN_HEIGHT ≈ 1.11 m`（第 4 根横档再上一个横档间距，和梯顶"再上一个横档间距"的算法一致）；`ladder_subgoal(height_full, frac)`（从 `LADDER_GOAL_MIN_HEIGHT` 到该 tile 梯顶高度的线性插值）、`ladder_x_of_height(height_full, h)`（给定高度在梯子中线上的 x，沿梯子直线反算）。
    - 为什么是 4 根横档而不是用户原话的 1-2 根（约 0.5-1.0 m）：量出来 1-2 根横档的高度只有 0.17-0.41 m，单腿抬一下就能上去（`box_ascent` 已经在练无手支撑踩上 0.70 m 高的箱子），子目标太低的话根本不需要抓栏杆、不是"爬梯子"；4 根横档 ≈ 1.11 m，明显超过单步能上的高度，从第一个子目标起就要用手抓栏杆，和梯顶时的爬法一致。
  - `tasks/acp/mdp/goal.py`：
    - `ladder_goal_enabled()`：读 `ACP_S3_LADDER_GOAL`（默认开；`off`/`0`/`false`/`no` 关闭，回到梯顶目标）。
    - `LADDER_GOAL_EMA_SPAN = 0.5`（和 `GoalTerrainCurriculum` 默认的 `promote_ema` 相同取值，但不读它、各自独立的常量，避免隔空耦合）、`ladder_subgoal_height(height_full, success_ema)`：`frac = clamp(ema / 0.5, 0, 1)`，调 `goal_terrains.ladder_subgoal`。等到该地形的 `success_ema` 爬到 0.5（晋级线）时子目标已经等于梯顶，即"够资格晋级时已经在爬全程"，晋级后 `success_ema` 不会重置，但会按新一级的实际成功率继续更新，如果新一级一开始爬不上，子目标会在几个回合内自动回落（不是晋级即清零的硬重置）。
    - `AcpStage3GoalCommand`：新增 `_ladder_type_idx`（arena 里 "ladder" 的类型下标，没有则 -1）、`_ladder_curriculum_active`（懒加载属性：`"goal_terrain" in env.curriculum_manager.active_terms`，即地形课程是否在跑）、`_ladder_subgoal()`（按 `tile` 的梯顶高度和该 env 的 `success_ema` 算子目标世界坐标，写回梯子中线上的点）。`sample_reset()`：梯子地形、训练中、非 retention 回合时用子目标替换梯顶目标；其余地形、reference env、retention 回合、`ACP_S3_LADDER_GOAL=off`、地形课程不在跑（`eval_goal` / `render_goal` / `check_goal_grasp` / `eval_planner_use` 都会 `cfg.curriculum.pop("goal_terrain", None)`）都不受影响，一律是原来的梯顶目标。
  - `scripts/acp/check_stage3.py`：`check_layout` 对梯子地形改用同一套函数算期望目标（而不是假设目标落在某个箱子表面上，子目标本来就不落在箱子表面）；新增 `check_ladder_goal`：扫 `success_ema` ∈ {0, 0.1, 0.25, 0.5, 0.75, 1.0} 验证子目标高度单调上升、ema=0 时等于 `LADDER_GOAL_MIN_HEIGHT`、低于梯顶，以及（把 `_ladder_curriculum_active_cache` 临时置 False，模拟地形课程不存在）地形课程不在跑时即使 `success_ema=0` 也始终是梯顶目标。
- 开关 / 默认：`ACP_S3_LADDER_GOAL`（布尔，默认开；`off`/`0`/`false`/`no` 关闭）。
- 验证（4090-48-4，新建 worktree `/data/miku/work/InstinctMJ-ladder-goal`，没有改动正在跑的 `InstinctMJ-progress-g1` / `InstinctMJ-progress`）：
  - 本地：`ast.parse` 三个改动文件通过（本地沙箱没有 torch / mjlab，没法在本地跑真实 import）。
  - 服务器 GPU1（`check_stage3.py --num-envs 64 --steps 200`，RP1 Stage 3）：全部项通过（`OK`）。新增的 `== ladder goal-height curriculum ==`：level 0（6 根横档，梯顶 1.584 m）在 ema {0, 0.1, 0.25, 0.5, 0.75, 1.0} 时子目标高度 1.113 / 1.207 / 1.348 / 1.584 / 1.584 / 1.584 m——单调、ema=0 处等于 `LADDER_GOAL_MIN_HEIGHT` 1.113 m、低于梯顶；地形课程不在跑时 ema=0 仍给出梯顶高度。原有的 `check_layout`（spawn/goal 落在地形表面）、env vs 解析式 reward 对拍（`goal_progress` 等相对差 0）、`goal_fall` 对拍、晋级/降级/retention/curriculum-through-reset 等全部照旧通过，说明这一项之外没有破坏既有对拍。
  - 评测隔离的端到端尝试：试过用现有的 `gripsoft_term_v24_s2`（Stage 2）checkpoint 跑 `eval_goal.py --types ladder`，但 Stage 3 runner 要求 checkpoint 来自 `contact_source='planner'` 的 Stage 3 训练，拒绝加载 Stage 2 checkpoint（和这次改动无关的既有限制，此前没有现成的 Stage 3 checkpoint）；没有另外去训一个 Stage 3 checkpoint 来跑这个评测。"eval 仍用梯顶目标"这一点由 `check_stage3.py` 的 `check_ladder_goal`（上面那条单测）证明：直接复现了 `eval_goal.py` 之类脚本弹出地形课程后 `_ladder_curriculum_active` 读到的那个条件，而不是训练一个 checkpoint 再跑一遍评测脚本。
  - 没验证：真正用这个开关训练之后 level 0-1 的成功率是否真的提上去了（下面「训练 / 评测记录」待补）。
- 实验效果：待补（还没有用这个改动开始训练；下面给出下一步训练验证的建议）。


#### goal_progress 改成纯进度差（γ = 1），价值上界按整回合计入（80d124e）
- 原因（progress_v24_s3 两个 run 跑到 it 2210 时看到的，见下面 ef086b1 一节的中途观察）：
  - γ = 0.99 时这一项是 `weight × (0.99 Φ' − Φ)`：原地不动每步扣 30 Φ，离目标越近扣得越多。想象里均值 −16.5（move2goal +31.5、standatgoal +8.4），实际成了"靠近目标的罚项"，不是进度奖励；梯子等级仍是 0。
  - `max_step_reward(goal=True)` 把 3000 整个权重当成每步都能拿到，目标 critic（Vfs）的价值上界从约 123 变成约 6123，等于不截断。
- 改动：
  - `tasks/acp/mdp/goal.py`：`goal_progress` 的 γ 默认 1（`PROGRESS_GAMMA`、`progress_gamma()`），即 `weight × (Φ' − Φ)`：不动为 0，前进时 = `weight × 朝目标的速度 × dt / d_ref`，后退扣回同样多。想象端读同一个参数，不用改。
  - `rl/acp/stage3_mdp.py`：`max_step_reward(goal=True)` 不再包含 `goal_progress`；新增 `goal_progress_bound()` = `weight × dt`（这一项折扣和的上界，对任何 γ ≤ 1 成立，推导在 docstring）。`stage3_runner.py`：`v_max_goal = 每步项上界 / (1 − γ) + goal_progress_bound()`，第一次策略更新时打印两个上界。
  - `ACP_S3_PROGRESS` 现在也接受 `off / false / no`（注释里一直这么写，代码原来只认数字）。
- 开关 / 默认：`ACP_S3_PROGRESS_GAMMA`（默认 1；`0.99` 回到 ef086b1 / 051f469 的形式，必须在 (0, 1]）；`ACP_S3_PROGRESS`（权重，默认 3000，`0 / off` 关闭）。
- 验证（4090-48-4 GPU 4，RP1 Stage 3、v24）：
  - `check_stage3`（64 env × 200 步）全部通过；`goal_progress` env vs 解析式相对差 0；同样的小随机动作下它的 mean|env| 从 7.13（γ 0.99）降到 0.605（γ 1），即原地不再扣分。
  - 12 次迭代的 Stage 3 训练（512 env，从 gripsoft_term Stage 2 m10000 起）打印 `value bounds: Vm 23.0, Vfs 183.0 (goal_progress: episode bound 60.0, gamma 1.0)`（123 + 60）。第一次冒烟打印的是 6183：筛选条件写错，这一项仍从"不在 REF_ONLY_TERMS"那条漏进去，改掉后才是 183。
  - 没验证：`ACP_S3_PROGRESS_GAMMA=0.99` 的整条路径（代码路径和 051f469 相同，只是上界换了）。
- 实验效果：待补（progress_g1_v24_s3 两个 run，见「训练 / 评测记录」）。

#### RP1 模型文件每台机器共享一份，新 worktree 不用再拷（0d78142）
- 原因：`robot_24dof.xml` 和 `meshes/` 不进仓库（rp1_description 没给许可证，仓库又是公开的），以前放在每个 worktree 的 `assets/resources/acp_rp1/` 里，被 git 忽略，所以每建一个 worktree 都要手动拷一遍（12-04 4090-15 的 gripsoft run 就死在缺这个文件上）。直接提交进仓库的方案因为许可证问题没采用。
- 改动：
  - `assets/acp_rp1.py`：模型目录 `ACP_RP1_MODEL_DIR` 按顺序取：环境变量 `ACP_RP1_MODEL_DIR` → worktree 自己的 `resources/acp_rp1/`（里面有 `robot_24dof.xml` 时，即旧布局，已有 worktree 行为不变）→ `~/rp1_resources/acp_rp1/`（每台机器一份）。机器人和 DH116S 手的网格都从这里读；手的 `dh116s_<side>.xml` 仍在仓库里。
  - `fetch_rp1_description` 下载到 `ACP_RP1_MODEL_DIR`；`build_rp1_dh116s` 默认输出到那里，同时刷新仓库里的两个手部文件；`finger_physics_test` 跟着改。`.gitignore` 里旧路径继续忽略。
- 开关 / 默认：无行为开关；`ACP_RP1_MODEL_DIR` 只用来指定别的模型目录。
- 验证：
  - 4090-48-4：没有模型副本的新 worktree（读共享目录）和带副本的旧 worktree 编译出的机器人（nq 31、71 个 geom、29 个网格、39.109 kg）及左右手，几何 / 惯量 / 关节范围 / 网格顶点的摘要完全一致；Track、Stage 3 的 RP1 env cfg 能加载；环境变量覆盖生效。
  - 4090-48-4 GPU 6：没有模型副本的 worktree 上 Stage 3 RP1（v24，512 env，从 gripsoft_term Stage 2 m10000 起）训练 6 次迭代并存盘。
  - 4090-48-1：`build_rp1_dh116s --out-dir <临时目录>` 正常生成，写回仓库的两个手部文件和已提交的逐字节相同。
  - 没跑：`fetch_rp1_description` 的真实下载（下载逻辑没动，只改了目标目录）。
- 实验效果：不改变任何数值（编译出的模型相同）。共享目录目前在 4090-48-1 和 4090-48-4 上建好（64 个文件，67 MB）；其他服务器已有的 worktree 照旧用自己的副本，`fleet/deploy.sh` 部署时会把 `~/rp1_resources` 一起带过去。

#### check_stage3：`track_planned_contact` 的对拍补上冻结落点（对拍脚本的问题，训练不受影响）
- 原因：`051f469` 上 `check_stage3` 只有一项不过：`track_planned_contact` 解析式和 env 相对差 0.25（阈值 0.05）。这个差从 12-02 `ACP_PLANNED_CONTACT=surface` 成为默认形式起就有（下面 953fc25 一节记过"改动前就有"），和 `goal_progress` 无关。
  - env 的 `rewards.track_planned_contact`（surface）：接触中的部位拉向**冻结落点**（最后一次离地时的目标），状态记在 command term 上。
  - 对拍调用的 `reward_mixed(planned=None)` 没有冻结落点，接触中的部位直接不计分，所以两边差出一截。
  - 训练不走这条路径：`runner.sync_env_reward` 丢掉 env 的这一项，用规划器目标和 runner 自己维护的冻结落点（`frz_w` / `frz_m`）重算；想象端用 `planned_targets` 带冻结落点。
- 改动（只改 `scripts/acp/check_stage3.py` 的 `check_rewards`）：surface 形式下，对拍脚本按 env 的规则自己推进冻结落点（`freeze_targets`，新回合清空），用 `planned_contact_reward` 算这一项再和 env 比；不带冻结落点的旧比法保留成一行参考输出，不计入失败。legacy 形式走原来的比法。
- 开关 / 默认：无（跟随 `ACP_PLANNED_CONTACT`，默认 surface）。
- 验证：4090-48-4 GPU 6，RP1 Stage 3、v24、64 env × 200 步（`/data/miku/runs/launch/progress_check_s3d.log`）：
  - `track_planned_contact` 相对差 0.251 → 4.6e-08，`check_stage3` 全部通过（`OK`）；`goal_progress` 相对差 0。
  - 不带冻结落点的参考值这次是 0.171（上一次 0.251，随采样变）。
- 实验效果：不改变训练和评测的任何数值。

#### Stage 3 统一的 3D 势函数奖励 goal_progress（全 goal 地形）（ef086b1、051f469）
- 改动：
  - 新奖励项 `goal_progress`（`tasks/acp/mdp/goal.py`）：potential-based shaping `r = weight × (γ Φ(s') − Φ(s))`，`Φ = clamp(1 − d3 / d_ref, 0, 1)`，`d3` 是骨盆到目标点的 3D 距离，`d_ref` 是 tile 的出生→目标距离（`GoalArenaTables.progress_ref`，按 spawn / goal patch 的加权中心算）。作用于所有 goal 地形，参考 env 上掩码为 0。
  - `move2goal` 的水平项不动，新项叠加；上一状态的势取 goal 命令上存的骨盆位置（回合第一步为 0）。
  - 注册在 `acp_stage3_env_cfg.make_stage3_rewards()`；权重 `ACP_S3_PROGRESS`（默认 3000，`0` 关闭；50 Hz 下一次完整爬升的势总额约 `weight × dt` ≈ 60，约 move2goal 整回合的 12 %）。
  - 想象端同步：`ACPStage3MDP.goal_terms` 用 `progress_prev`（transition 起始骨盆，`_return_goal` 的 `fk_start`）算同一个势函数，`GOAL_TERMS` 和 `max_step_reward(goal=True)` 都包含它；`check_stage3` 的 env vs 想象对比传入 env 记录的上一状态骨盆（`_progress_prev_used`）。
- 原因：S3 goal env 的奖励只有水平速度，梯子（和高台阶）的垂直进度没有任何信号：12-05 的 gripsoft_term v24 S3 里 `terrain_level/ladder` 两路都是 0、eval 梯子全 0 且全是 15 s 超时。统一的 3D 势函数比按梯子特判更符合“到达目标”的语义，potential 形式不奖励上下摩擦。
- 开关 / 默认：`ACP_S3_PROGRESS`（权重，默认 3000；`0` 回到只有 move2goal 的旧行为）；gamma 0.99，参数 env / 想象共享。
- 验证：`py_compile` 6 个文件通过；`check_stage3`（4090-48-4，RP1 Stage 3、v24）里 `goal_progress` 的 env vs 解析式相对差为 0，补上 `track_planned_contact` 的冻结落点后整份检查通过（见上一节）；训练见「训练 / 评测记录」的 progress_v24_s3。
- 实验效果：待补（progress_v24_s3 跑完后补）。训练中途看到的两点（it 2210，见该 run 记录）：
  - ef086b1 注册奖励时用了没导入的 `GOAL_COMMAND`，Stage 3 任务一建 env 就 NameError（`py_compile` 查不出），051f469 改成 `acp_cfg.GOAL_COMMAND`。
  - 这一项在想象里的均值是**负的**（约 −16.5，同时 move2goal +31.5、standatgoal +8.4）：γ = 0.99 的势函数形式里，原地不动每步是 `(γ − 1) × Φ × weight` = −30 Φ，离目标越近扣得越多；它不改变最优策略（回合内求和只剩首尾两项），但量级和 move2goal 同级，不是原来估的 12 %。
  - `max_step_reward(goal=True)` 把 3000 整个权重算进每步上界，目标 critic 的价值上界 `v_max_goal` 从约 123 变成约 6123，等于不再截断（这一项整回合的总额其实不超过 `weight × dt` ≈ 60）。两点在 80d124e 改了（见上一节）。

#### Stage 3 的 `arm_posture` 也豁免"规划器给了手部目标"的手臂（66076e9）
- 改动：
  - `rl/acp/runner.py` 的 `plan_contacts`：把规划器输出里有效的目标掩码（只算本步拿到规划器指令的环境）写到 `env.planner_target_mask`（N, 9），每次做动作前更新，所以它就是这一步开始时策略拿到的规划结果。
  - `tasks/acp/mdp/goal.py` 的 `arm_posture`：一条手臂的"忙"条件从"肘或手**已经在接触**"放宽为"接触**或**规划器给肘或手的目标有效"。没有 `planner_target_mask` 属性时（`check_stage3.py` 的对拍脚本）行为不变。
  - `stage3_mdp.goal_terms` 的说明同步。想象一侧本来就用规划器掩码（`planned_mask`），这次是让真实转移上的环境奖励（`sync_env_reward` 用的就是环境奖励项）与想象一致。
- 原因：Stage 3 的梯子一直是 0。分析发现目标环境里手部只剩惩罚：`track_grasp` 在 Stage 3 权重 0，`grip_effort` −0.5 全环境生效，`arm_posture`（−2.0）又把没有接触的手臂往默认姿势拉，于是策略干脆不伸不抓（`goal_held_frac` 持续下降，`diag_ladder_s3` 一次都没抓住）。规划器给出手部目标时，手臂应该被当作"要用"的手臂。
- 开关 / 默认：没有环境变量，默认即新行为。`ACP_ARM_POSTURE` 仍然控制这一项的权重（0 / off 关掉整项）。
- 验证：`py_compile` 通过；4090-48-1 上从新 commit 建 worktree `/data/miku/work/InstinctMJ-armfree`（起重前把 `assets/resources` 从 gripsoft-term 拷过去，仓库里不带），跑单测 `test_armfree.py`（假环境，覆盖"无掩码 / 左手目标 / 右肘目标 / 左肘接触 / 非目标环境"五种情况，全部通过）；用 v24 数据 + v24 cdist Stage 2 m10000 起 60 次迭代的 Stage 3 冒烟，规划器正常运行、无报错，`arm_posture` 仍是 −2.0。
- 实验效果：待补（需要在 Stage 2 → Stage 3 的训练里重训对比，看梯子和 `goal_held_frac` 有没有起色）。

### 2026-12-04

#### 两个诊断评测脚本：规划器输出干预（`eval_planner_use.py`）、跟踪器接触目标干预（`eval_tracker_targets.py`）
- 改动：
  - `scripts/acp/eval_planner_use.py`：在 `eval_goal` 同一套目标环境上（同一 arena、出生点 / 目标采样、成功判定、同一 torch seed），把策略读到的东西逐项干预后各跑一遍回合队列，看成功率：`none`（规划器的 9 个接触目标全部置零）、`feet_none` / `feet_only` / `arms_none` / `arms_only`（只删足部 / 肘腕 / 保留其中一组）、`shuffle`（用别的环境的规划器指令）、`shift_x` / `shift_xn` / `shift_y` / `shift_yn`（有效足部目标沿骨盆朝向坐标系的 x / y 平移 `--shift`，默认 0.15 m）、`scan_center`（策略的 9×7 高度扫描换成骨盆正下方那一格，规划器仍读真实扫描）、`scan_center+none`（两样都没有）。
  - 同时量**落脚点跟随**：每次落脚（实测接触从"离地 ≥ `--min-air` 步"变成"着地"）记录踝关节水平位置，与 `lag` 步之前**原始**（干预前）规划器给该脚的目标比较，投影到那一步的骨盆朝向坐标系。平移干预的"跟随增益" = (平移后落脚均值 − 基线均值) / 平移量，1 = 脚落在平移后的目标上，0 = 落脚与目标无关。
  - `scripts/acp/eval_tracker_targets.py`：包装 `eval_tracker`，在策略观测归一化器的入口挂一个钩子，对接触目标做 `none`（全置零）或沿 x / y 平移，用于 Stage 1（参考接触目标）和 Stage 2（规划器接触目标）。只影响策略读到的观测，不改环境。
  - 两者都复用环境的 `targets_slice` / 扫描切片和 `AttentionContactPlanner.decode`。
- 原因：同事提出 Stage 3 的策略可能是靠自己的高度扫描 + 目标奖励端到端过地形，规划器只对手部有用；要在我们的设置里验证。
- 开关 / 默认：独立诊断脚本，不进入训练和评测默认流程，无环境变量。
- 验证：4090-48-1 GPU 0 小规模冒烟（3 类地形 × 2 级 × 8 回合 × 4 种干预）跑通；全量结果见「训练 / 评测记录」的 `gpolicy_s23` 一节。`eval_tracker_targets.py` 的平移干预还没跑完（见该节）。
- 实验效果：见「训练 / 评测记录」。

#### RP1 连续握力与握力消耗（2c7dbd3、8d4a2c9）
- 每只手的握紧程度由 `g = sigmoid(a / 0.5)` 给出。弹簧阻尼力先限幅到 250 N，再乘以已挂杆手的 `g`。仿真和想象共用握持强度与锚点的处理，世界模型增加 8 维握持上下文。
- 默认启用。用 `ACP_GRASP_SOFT=0` 恢复离散抓放。默认 `ACP_GRIP_EFFORT=-0.5`，对两手已挂杆的强度平方取均值后加权。平均握力按挂杆手计数，力饱和率按各手的 `g × 250 N` 计算。
- 4090-48-1 上，逐步对照覆盖 64 个环境、300 步，抓放、握持奖励和握力消耗一致。混合 v24 的 Stage 1 在 `ffc9aa9` 上完成 80 轮冒烟，前 20 轮只训练世界模型。统计修正在 CPU 上核对了分母、空样本和消耗梯度。
- 正式训练结果待补。旧硬开关 Stage 1 的 `grasp/close_cmd_frac` 在第 30000 轮为 0.8342（cdist）和 0.9589（nocdist）。

#### Stage 1 终止条件和同事一致；Stage 2 / 3 的摔倒倾斜阈值改成同事的（26ef9ef）
- 改动：
  - RP1 Stage 1（`Instinct-ACP-Track-RP1-v1`）的失败条件换成同事 PartyMimic 的默认（`partymimic/acp/mdp.py` `TermCfg`）：骨盆高度 `|z − z_ref|` > 0.25 m（`base_pos_too_far`）、倾斜 `|R_zz − R_zz_ref|` > 0.8（`base_pg_too_far`）、骨盆水平距离 > 0.5 m（`base_xy_too_far`），每步和同一时刻的参考帧比较（窗口 0）。脚终止 `foot_pos_too_far`、躯干 `contact_violation` 关掉（阈值 `UNREACHABLE`，runner 仍记录），`pelvis_fall` 和片段结束处的两项不注册。入口 `acp_env_cfg.apply_stage1_terminations`。
  - Stage 2 / 3 保持我们的距离检查（`apply_eval_terminations`：任何时刻骨盆水平 / 竖直 > 1.0 m，片段结束时水平 > 0.5 m、竖直 > 0.25 m），摔倒 `pelvis_fall` 的倾斜判据改成同事的 `|R_zz − R_zz_ref|` > 0.8（原来是固定 70° 倾斜、参考更倾斜时放宽 20°）。高度判据（骨盆低于 0.4 m，参考更低时放宽）不变。`FailureSpec.fall_tilt_deg / ref_tilt_margin_deg` 换成 `fall_tilt`，`failure.fall_limits` 只返回高度限。
  - `eval_tracker` 对 Stage 1 任务也套用 Stage 2 / 3 的评测失败集，鲁棒评测的成功判据不随 Stage 1 的训练终止变。
  - 新增仓库根目录 `AGENTS.md`：改代码和调试默认在服务器上，以及上面的终止条件约定。
- 原因：Stage 1 和同事的实验对齐，方便直接比较；摔倒的倾斜判据和同事的阈值写成一样，Stage 2 / 3 的距离检查保留我们的。
- 开关 / 默认：`ACP_STAGE1_TERMS`（默认 1，只在 `ACP_EVAL_TERMS=1` 时生效）；`ACP_STAGE1_TERMS=0` 时 Stage 1 和 Stage 2 / 3 一样用评测失败集；`ACP_EVAL_TERMS=0` 仍是旧的跟踪终止集（含脚 0.5 m 和躯干接触）。Stage 2 配置 `stage1_terms=False`，不读这个变量。摔倒倾斜没有开关（旧的 70° 判据已删）。
- 验证：py_compile 通过；4090-9 CPU 上构造 RP1 Stage 1 / 2 / 3 任务 cfg（ACP_DATASET=v16）：Stage 1 只有 base_pos_too_far 0.25、base_pg_too_far 0.8、base_xy_too_far 0.5（脚终止关），Stage 2 / 3 是评测失败集且 pelvis_fall 的 fall_tilt=0.8；fall_ratio 小张量测试（直立参考：倾斜 70° 不触发、80° 触发；骨盆 0.3 m 触发、参考同样 0.3 m 不触发）；4090-48-1 GPU 2 上 Stage 1（Instinct-ACP-Track-RP1-v1，ladder-only 数据集，512 env）跑 60 次迭代无报错。没跑 Stage 2 / 3 的训练和 eval_tracker（只验证了 cfg 和失败判据）。
- 实验效果：待补（Stage 1 / 2 / 3 用新终止条件训练后补，对照 v24 上用旧终止条件的 run）。
- 注意：新的摔倒倾斜判据对称，和同事一样：机器人比参考更直立、R_zz 差超过 0.8 也算摔倒（例如参考躺平或接近躺平、机器人却直立），这和旧判据不同（旧的只看机器人本身是否倾斜）；参考直立时，机器人倾斜约 80° 以上才触发，比原来的 70° 略松。get_up 类参考片段上的影响要看 Stage 2 / 3 的评测数字。

#### 采样器先验改为按"权重 × 时长"分配；训练集换成 v24（642c666）
- 改动：
  - `ReturnBins` 的片段权重先验从 `base_b = w_c / n_c` 改成 `base_b ∝ w_c`：片段的每个 1 s bin 都拿到片段权重，所以一个片段的先验质量 = 权重 × bin 数（时长），一个来源的占比 = Σ 权重 × 时长。这个先验同时是 explore 那一半和聚焦项的先验。
  - 启动时的 `[bins] clip-weight prior (...)` 一行会写明是哪种先验，并给出各来源的占比。
  - `MOTION_FOLDER` 换成 v24：v23 去掉 climb_yzq 里 php_highclimb（40）、php_lowclimb（40）、climbing_up_down（9）共 89 段，它们的时长占比 6.6 % 全部给梯子。详见 `docs/datasets/training_mix.md` v24。
  - `merge_datasets --exclude`、`split_holdout` 的说明改成按时长先验的含义（代码没改）。
- 原因：v23 的权重按时长占比构建（`build_v23.sh`），采样器却按片段数分配权重。梯子片段平均 21.5 s，实际只拿到 5.5 %（目标 13.5 %）；vault 片段最短，拿到 18.3 %（目标 10 %）。gpolicy 两条 s1 训练里，梯子前 1 万 iter 只占约 3 % 的起点，到 m30000 梯子 0 / 224。用户 12-04 选了改采样器先验，同时删掉两条训练都完全没学会的 PHP high / lowclimb 和 climbing_up_down。
- 开关 / 默认：runner 配置 `return_clip_weights_by_time`，默认 True（新的时长先验）；False 回到旧的按片段先验。只在 `return_clip_weights=True` 时生效（RP1 三个阶段默认开，G1 默认关）。用 `ACP_DATASET=..._v23` 可以回到 v23。
- 验证：py_compile；在 4090-48-1 上用真实片段长度（stub motion buffer，CPU）构造 `ReturnBins`：
  - by_time=False 在 v23 上复现了旧的占比（梯子 5.5、vault 18.3 %）。
  - by_time=True 在 v23 上的占比是梯子 13.5、vault 10.0、梅花桩 12.2 %，和构建目标一致。
  - by_time=True 在 v24 上：梯子 20.2、climb_yzq 5.4 %，其他来源和 v23 相同。
  - 还没在训练里跑过。
- 实验效果：待补（需要用 v24 + 新先验重训 gpolicy s1）。

#### 策略自己控制双手抓 / 放，世界模型和想象里同步（4078904）
- 改动：
  - 新抓握模式 `ACP_GRASP=policy`（`tasks/acp/grasp.py` 的 `PolicyGraspCfg` / `PolicyGrasp`），三个阶段都用。
  - **动作**：多 2 维（`grip`，左手、右手，> 0 表示握），排在 24 个关节后面，共 26 维；这两维不驱动任何关节。
  - **抓放规则**：每个环境步判断一次。指令为"松"就干净松开。指令为"握"且手里没握东西时，抓住离握点最近的一根杆，条件是距离 ≤ r_hand + 6 cm、手速 < 0.5 m/s。可抓的杆是参考片段地形上的任意一根，Stage 3 目标环境里是所在地块上的杆。不看参考标签，也不判断应该抓哪根。弹簧、250 N 力上限、拉开 8 cm 滑脱和滑脱后的冷却时间都和原来的力抓握一样。
  - **观测** `grip_state`（8 维）：每只手是否握住；握点到最近一根杆表面的向量，用估计的骨盆朝向坐标系表示，离杆超过 0.2 m 时为 0。
  - **奖励** `track_grasp`：两只手取平均，每只手"握住与否"和"参考手是否握着杆"一致就得 1 分。权重和 `track_contact_target` 一样（1.5）。Stage 2 随 `1 - eta_rew` 淡出；Stage 3 只算参考环境，权重 0，和其他参考接触项一致。
  - **世界模型和想象**（`rl/acp/grip.py`）：想象里用和仿真完全相同的规则推进抓握状态：世界模型那一步之前判断抓 / 放，结束状态上判断滑脱。世界模型输入多 8 维，是这一步的抓握状态（是否握住，以及骨盆坐标系下的锚点 - 握点），让它学到弹簧拉力的作用。回放缓存里存"这一步用的抓握"（世界模型训练窗口用）和"这一步之前的抓握"（想象起点用）。想象里的 `grip_state` 和 `track_grasp` 用的也是同一套函数。
  - 动作维数变成 24 + 2：观测里的上一步动作、回放缓存、归一化器都跟着变；`mdp.pad` 只映射关节；两维握指令单独加采集噪声（`grip_action_noise` 0.3）。24 维动作的旧 checkpoint 不能加载，会直接报清楚的错误。
  - 顺带修了两个问题：`train_pipeline.sh` 里某个阶段的最新 checkpoint 已经是 `model_N`、但 `.done` 没写出来时（在最后一次存盘后被停或被杀），现在直接标记为完成，不再每次续训 0 步、永远卡在这一阶段；`bar_closest` 去掉了一次主机到显卡的张量拷贝，否则策略更新的 CUDA graph 捕获会报错。
  - 新增检查脚本 `scripts/acp/check_policy_grasp.py`：在同一批真实状态上对比仿真和想象的抓放。
- 原因：原来的力抓握在参考标签说"握"时就把手吸在杆上，策略和世界模型都看不到这个状态（`diag_wm_grasp` 的结论），握不握也不由策略决定。12-03 只练梯子的对比里，ACP 和 PPO 都学成了"挂在梯子上不往上爬"。用户 12-03 要求让策略自己控制抓放，并且在世界模型里学会抓和放。
- 开关 / 默认：RP1 三个阶段默认就是 `ACP_GRASP=policy`；`ACP_GRASP=1` 回到按标签计时的力抓握，`finger`、`0` 和原来一样。`ACP_GRASP_FORCE`、`ACP_GRASP_ENGAGE` 对 `policy` 模式也有效。之后用默认设置启动的三阶段流水线都会是 26 维动作，旧的 24 维 checkpoint 不能接着训。
- 验证：
  - `check_policy_grasp`（4090-48-1，64 个环境 × 300 步）：梯子片段的参考关节目标，握指令取"参考手握杆时握"，再随机翻转 5 %。期间抓上 930 次、松开 836 次。想象算出的抓握在每个手-步上都和仿真一致；锚点误差 0.008 mm；`grip_state` 误差 1e-5；参考标签和 `track_grasp` 完全一致；在结束状态上判断滑脱，与仿真逐子步判断的结果 99.99 % 一致。
  - 配置检查：S1 / S2 / S3 都是 26 维动作，`track_grasp` 权重 1.5 / 1.5 / 0；`ACP_GRASP=1` 下配置和原来完全一样；`ACP_CONTACT_DIST` 开和关两种组合都正常。
  - 冒烟流水线（5090D-3，`exp_v16_ladder_only`，1024 个环境，80 / 40 / 40 次迭代）Stage 1 → 2 → 3 全部跑完。第一次冒烟在策略更新的 CUDA graph 捕获时报错，修了 `bar_closest` 后通过。
  - 按用户要求，这次只验证逻辑正确，不看成功率。
- 实验效果：待补，见「训练 / 评测记录」里的 `rp1_gpolicy_cdist_s1` 和 `rp1_gpolicy_nocdist_s1`。

#### contact_target_dist 改成默认开启，权重限定 ≤ 0（f8a5a25）
- 改动：`ACP_CONTACT_DIST` 不设时**默认开启**，设 `0`/`off`/`false`/`no` 才关掉（原来默认关，设 `1` 才开）。`ACP_CONTACT_DIST_W` 如果是正数
  就直接报错：这一项的值是距离（≥ 0），只能当惩罚用，正权重会变成奖励机器人离目标更远。其他参数不变（-2.0/m，轴权重 1,1,2，截断 0.5 m）。
- 原因：用户 12-04 要求这一项默认开，并确认它是惩罚。
- 开关 / 默认：`ACP_CONTACT_DIST` 默认开；`ACP_CONTACT_DIST=0` 回到旧行为。影响 acp_reconstruct 上之后新起的所有 ACP 训练（所有阶段，
  Stage 2 随 `1 - eta_rew` 衰减）。
- 验证：`py_compile` 通过（本机没有 torch/mjlab）。按用户要求没有跑冒烟测试；这一项本身的计算已经在 4090-48-1 的 cdist 训练里跑了 4 小时以上没有报错，
  这次只改了开关的默认值和权重检查。
- 实验效果：同上面 `contact_target_dist` 一节（model_10000 抬脚 0.294 m 对 0.186 m）。Stage 1 it 30000 只练梯子：success 0.52 对
  0.38（无这一项的 `ladonly_acp`），m24000 时 0.34 对 0.05；摔倒（pelvis_fall）0.18 对 0.10 更多。单 seed，详见「训练 / 评测记录」
  `rp1AcpTrackV1_cdist_cdist`。

#### 把 acp-scan-soft 上剩下的 5 个提交搬到 acp_reconstruct（7153673、b028247、eb73bfa、dac3041、ce4274a）
- 改动：按原顺序 cherry-pick `0415148`、`b26eac9`（eval_tracker 迈步指标，见 12-03 一节）和 `19a462a`、`07fdcd6`、`7578ffa`（MOTION_FOLDER
  v20 → v21 → v22 → v23）。之后 `acp_reconstruct` 包含 `acp-scan-soft` 的全部提交，`src/` 只差 `scripts/acp/ladder/mixamo/README.md`
  （acp_reconstruct 自己改的 FBX 路径）。v21–v23 的内容见 `docs/datasets/training_mix.md`。
- 原因：12-04 起默认分支改成 `acp_reconstruct`，用户要求把 `acp-scan-soft` 上有而这里没有的功能都搬过来。
- 开关 / 默认：迈步指标总是输出（`--step-min-steps 3`）；**默认训练集从 v20 变成 v23**（`ACP_DATASET` 可覆盖）。
- 验证：cherry-pick 无冲突；两个改动的文件 `py_compile` 通过；`git log --cherry-mark` 确认 acp-scan-soft 上没有剩下没搬的提交；
  5090D-4 上 v23 目录存在（1618 个 npz，有 SOURCES.txt / build_v23.sh）。v23 只在 5090D-4，别的机器训练前要拷过去。
- 实验效果：迈步指标已在 `steps_v16_all` 里用过（见「训练 / 评测记录」）。fleet 扫描（12-04 01:03）里没有用 v23 的训练，效果待补。

### 2026-12-03

#### eval_tracker 加迈步指标（0415148、b26eac9，acp-scan-soft）
- 改动：每个片段族多报两个数：机器人脚的落地次数 / 参考的落地次数，和双脚同时着地的步占比（机器人 / 参考）。机器人用实测接触、参考用
  接触标签，两边用同样的去抖（开着连续 `--step-min-steps` 步才算着地，关着同样步数才算离地，默认 3），只数离地 → 着地。JSON 里在
  `families.<族>.stepping` 和 `overall.stepping`。
- 原因：yzq 的 PartyMimic（jobs.txt A.73）发现 Stage 1 在参考指令下不迈步（落地次数只有参考的 0.30–0.60、双脚着地 82–93% 对参考
  52–66%），要在我们的 checkpoint 上量同样的东西。
- 开关 / 默认：没有开关，总是输出；`--step-min-steps 3`。
- 验证 / 结果：第一版不去抖，LAFAN 上落地次数比 1.75（实测接触在支撑期断断续续，被重复计数），b26eac9 加了去抖。去抖后 walk4 一批
  1.36，双脚着地 0.81 对参考 0.83，落地次数比仍偏高，所以落地次数比只看趋势，双脚着地占比更可靠。

#### 新增 contact_target_dist：按轴 L1 距离惩罚（afbfa12 = acp-scan-soft 的 8a7ddfc cherry-pick 到 acp_reconstruct）
- 改动：新 reward 项 `contact_target_dist`（`tasks/acp/mdp/rewards.py` 的 `contact_target_dist` + 公用公式 `contact_target_distance`，
  `rl/acp/mdp.py` 镜像想象端），作用于全部 9 个接触体（不只是手）：`sum_b m_b sum_a w_a min(|e_ba|, clip) / max(1, sum_b m_b)`，
  `e = link 原点 - 参考 link 位置`（当前接触帧，或接触前 `dist_target_approach_s` 内的下一次接触起点；`commands.py`/`motion.py` 新加一张
  独立的目标表 `table_dist_target`，不复用 `track_contact_target` 的 0.25 s 窗口），世界 x/y/z 分别加权（`axis_weights`，误差先按 `clip`
  逐轴截断）。这是一个惩罚（权重给负数），不是 `track_contact_target` 那种 0–1 的 exp 核。按 `track_contact_target` 同样方式在 Stage 2
  的 `(1 - eta_rew)` 衰减里。
- 原因：`track_contact_target` 用 `exp(-e²/0.2²)`、只在接触前 0.25 s 才显示目标：脚离下一根横杆还有 0.4–0.5 m 时拿到的 reward 和梯度几乎
  是 0，没有任何力促使机器人抬脚——这是梯子微调时"脚卡在第二根横档不抬"的一个候选解释。改用 L1 距离（而不是会在远处饱和成 0 梯度的
  exp 核）、把目标窗口放宽到 1 s（覆盖整个摆动相，而不只是落地前最后 0.25 s），这样远离目标时梯度也不会消失。
- 开关 / 默认：`ACP_CONTACT_DIST`（"1"/"on"/"true"/"yes" 开，其余都是关，默认关）。开启时 `ACP_CONTACT_DIST_W`（默认 -2.0，每米）、
  `ACP_CONTACT_DIST_AXES`（x,y,z 权重，默认 `1,1,2`，z 权重更高）、`ACP_CONTACT_DIST_CLIP`（每轴误差截断，默认 0.5 m）。关闭时这一项根本
  不注册进 reward 字典（和 `track_planned_contact` 在 Stage 1 权重给 0 但仍注册的做法不同）。
- 验证：本机 `python -m py_compile` 5 个文件通过（本机没装 torch/mjlab，不能 import）。服务器上：4090-9 `smoke_cdist` 冒烟跑通
  （`SMOKE_OK`）；4090-48-1 GPU7 的 `rp1AcpTrackV1_cdist_cdist`（同一份改动，服务器 worktree 上的提交是 4429f9f）从 12-03 20:53 起连续训练，
  12-04 01:03 到 it 22540 没有报错，说明这一项在训练里能正常算。
- 实验效果（初步，详见「训练 / 评测记录」的 `rp1AcpTrackV1_cdist_cdist`）：model_10000 对比 `ladonly_acp`（无这一项），3 条梯子片段 × 3 次，
  两脚平均最大抬脚高度 0.294 m 对 0.186 m，"几乎不抬脚"的次数 0/18 对 5/18，lean30 上 3 次都撑到 608–610 步（对照 80–567 步）。
  方向和设计一致，但样本小、checkpoint 只到 1/3；爬梯成功率的最终结果待补。

#### 项目目录整理（782142a，以及它之后的目录整理提交）
- 改动：`datasets/` 和 `logs/` 都不进 git；`datasets/` 只放从服务器拷下来的数据集预览视频，按 `datasets/<场景>/<版本>/` 存放；`logs/` 放 checkpoint、tensorboard 和训练/评测的渲染视频（`logs/eval/<run>_<checkpoint>/`）。本地原来的 `videos/` 拆到这两处后删掉。仓库里的 Mixamo 梯子 FBX（`ladder_dataset/`，333228a 加入）取消跟踪，原文件放到 `4090-9:/data/miku/datasets/raw/mixamo_ladder_fbx_20261130/`（sha256 已核对）；`.gitignore` 加了 `*.fbx / *.bvh / *.c3d / *.tar.zst`。新增本文档、`docs/datasets/` 数据集归档和 `CLAUDE.md`。
- 原因：数据集只放在云端存储，不进代码仓库；改动、实验、数据版本都要有地方查。
- 开关 / 默认：无，不改代码。`scripts/acp/ladder/mixamo/README.md` 里的 FBX 路径改成了云端路径。
- 验证：`git check-ignore` 确认 `datasets/`、`logs/` 被忽略；FBX 的 4 个 sha256 两边一致。

#### 训练集 v20：加入 yzq 的 climb 和 vault（901bdf9、1dce43f）
- 改动：`MOTION_FOLDER` 改为 `..._amassstairs_v20` = v19 + `climb_yzq_v1`（174 段：or_climb、PHP 双手撑上 0.6–0.76 m 箱子、PARC 箱子等）+ `vault_yzq_stk4_v1`（40 段）。两者各占 10.6% 采样，v19 的片段、权重、剔除项和留出 take 都不变，共 850 段。`partymimic_to_acp --terrain-json` 直接读 PartyMimic 的 terrain.json，非轴对齐的箱子带四元数保留（以前会让整段失败）。
- 原因：训练集里缺"双手撑上箱子"和更多撑越动作；yzq 的库里有现成的 RP1 版本。
- 开关 / 默认：默认用 v20；已在跑的 run 用自己的 `ACP_DATASET`，不受影响。
- 验证：转换脚本的箱子高度检查和 check_tile_fit 通过。数据集只在 5090D-4，还没定稿。

#### Stage 3 空闲手臂姿态项 arm_posture（6c9374f）
- 改动：Stage 3 的 goal env 加一项惩罚：没在用的手臂（肘和手没接触、也没有 planner 目标）偏离默认姿态的关节角平方和，权重 -2.0。env 和想象里同一个公式，日志 `goal/arm_posture`。
- 原因：v16_unify Stage 3 的策略走路时两臂一直向后伸直，没有任何项约束手臂姿态。
- 开关 / 默认：默认开；`ACP_ARM_POSTURE=<权重>` 改权重，`0/off` 关闭。只作用于 goal env。
- 验证：还没有用它训练过。

#### move2goal 改成速度线性奖励（953fc25）
- 改动：Stage 3 的 move2goal 原来是 1[朝目标速度 > 0.1 m/s]（想象里是 sigmoid），改成 `clip(v_toward / min(1.0, v_max), 0, 1)`：楼梯上 0.8 m/s 拿满分，其他 1.0 m/s；超过 v_max 不给分的规则不变。env 项和 `ACPStage3MDP.goal_terms` 同一个公式。
- 原因：旧的门控只要超过 0.1 m/s 就满分，正则项和 slippage 把策略推向最小的步子——v16 Stage 3 在平地上小碎步、楼梯 15 s 超时（约 0.5 m/s）。
- 开关 / 默认：没有开关（用户要求）。之后的 Stage 3 和之前比较 move2goal 数值时注意平均值会变小。
- 验证：check_stage3 的公式检查、env 与解析式对照通过（track_planned_contact 那一项对不上是改动前就有的问题）。

#### 训练集 v19：加入整条的撑越动作（0ca91b0）
- 改动：`MOTION_FOLDER` → `..._amassstairs_v19` = v18 + `vault_yzq_full_v1`（41 段，yzq 的 PKO002/003/014 RP1 重定向，箱高 0.49/0.64/0.77 m，整条不切段，箱子按高度场拟合）。和 parkour_v3 同样的总权重（13.4%），共 636 段。
- 原因：yzq 库里切好的片段几乎都把过箱那几帧切掉了（108 段里只有 7 段真的过箱），整条版才有完整的撑越。
- 开关 / 默认：默认用 v19（已被 v20 取代）。
- 验证：穿模和速度尖峰没有修，属于已知问题。

#### render_goal.py：Stage 3 各地形各等级的视频（bb773b8、4c8dda6）
- 改动：用 eval_goal 的环境（只有 goal env、固定地形格、无课程），指定（地形类型, 等级）每格跑一个回合，EGL 离屏渲染：侧视跟随骨盆，画目标球和到达圈，文字框显示类型/等级/时间/距离，结尾显示结果和触发的终止项。4c8dda6 修了结束的 env 没有 reset 的问题（auto_reset 关着）。
- 原因：eval_goal 只给成功率，看不到每种地形在哪一级、怎么失败。
- 验证：v16_unify Stage 3 m10000 渲染了 16 类 × L0/5/9 共 48 段（本地 `logs/eval/v16unify_s3_m10000/goal_grid/`）。

#### PPO 基线任务和 subset_dataset（de12c09）
- 改动：新任务 `Instinct-ACP-Track-RP1-PPO-v1`：同一个 RP1 跟踪环境，用 instinct_rl OnPolicyRunner + BeyondMimic 的 PPO 参数；env 奖励就是 ACP 想象里的奖励项，两者优化同一个目标；起点在片段上均匀采样。`eval_tracker` / `replay_episodes` 加 `--ppo-task`。`subset_dataset.py` 按正则抽出片段和它们的地形（软链接），例如 v16 的 28 段梯子 → `exp_v16_ladder_only`。
- 原因：梯子上 ACP 一直 0% 成功，要区分是"世界模型/想象学不会"还是"这个任务本身难"，用无模型的 PPO 做对照。
- 验证：5090D-3 冒烟测试通过；对比实验见训练记录 `ladonly_acp / ladonly_ppo`。

#### 训练集 v18：梅花桩改成浅坑（82988b3、efd9202）
- 改动：`stepstones_shallow_pit` 把梅花桩坑底从平台下 1.5 m 抬到 0.15 m，平台和石头的平面范围、顶面不变，用 mj_geomDistance 检查参考动作不碰新坑底（离坑底 ≥ 0.134 m）。得到 `stepstones_v13`，`MOTION_FOLDER` → `..._amassstairs_v18` = v16 只换梅花桩。Stage 3 程序生成的梅花桩地形仍是 1.5 m 坑。
- 原因：梅花桩是训练中成功率最低的一类（v14 Stage 1 末尾约 29% 不失败，失败里 67% 是掉坑的 pelvis_fall），用户要求训练数据改成浅坑。
- 验证：参考动作对新地形的检查通过；stepstones_v13 没写 README、没渲染，未定稿。详见 `docs/datasets/stepstones.md`。

#### stepstones_foreaft：石头前后加长（907eac2，已否决）
- 改动：把石头沿前进方向加长到每次落脚前后各留 15 cm，同一列的石头保持间距。
- 结果：用户否决，候选数据已删除，没有进任何训练集。原因：EKUT 很多石头排成一行、相距约一步，两边各留 15 cm 放不下，19–38% 的落脚达不到。不要再做这一版。

#### 梯子抓握默认改为"抓最近的杆"（4cfa351）
- 改动：外力抓握的 `bar_select` 默认从 "label" 改为 "near"：参考手标签只决定"什么时候可以抓"，抓哪根杆由机器人抓握点最近的杆决定；标签关闭或换杆时松手（0b08a93）。Stage 3 goal env 不变（本来就抓所在地形格最近的杆）。
- 原因：ladfix 对比实验（v16 m22000 续训到 32000、梯子占 60%）：near 的 climb ratio 0.17 vs label 0.09，从梯子中段滑落 0.12 vs 0.32 m，双手同时抓住 0.3 vs 0.1。
- 开关 / 默认：默认 near；`ACP_GRASP_BAR=label` 恢复旧行为。固定在旧提交的 run 仍是 label。

#### 诊断开关 ACP_NO_LEG_RUNG（348d9b5）
- 改动：横杆（半径 ≤ 4 cm 的圆柱/胶囊）设 contype 4 / conaffinity 0，RP1 除大腿/小腿（hip_yaw、knee）外的碰撞体 conaffinity 1|4：横杆穿过大腿小腿，但仍和脚、手、手臂、躯干碰撞。
- 原因：参考动作里膝盖离中间横杆只有 1–3 cm，怀疑策略卡在"一步跨两根横档"是因为膝盖顶杆。
- 开关 / 默认：默认关，`ACP_NO_LEG_RUNG=1` 开，仅用于诊断。
- 验证 / 结果：CPU 检查通过（横杆穿过小腿无接触、在脚下有接触）。实验 `ladfix_nlr`：climb 0.07 vs 对照 0.12，**膝盖碰杆不是瓶颈**。

#### 外力抓握 near 模式和实验开关（099b36c 12-03 00:00、0b08a93 02:19）
- 改动：`GraspCfg.bar_select`（`ACP_GRASP_BAR=label|near`）、`ACP_GRASP_FORCE`（单手上限，默认 250 N）、`ACP_GRASP_ENGAGE`（吸附距离，默认 6 cm）。0b08a93：near 模式下参考标签换杆就松手，且在标签下次变化前不能再抓刚松开的杆。
- 原因：label 模式只能抓参考标签指的那根杆、且要在 6 cm 内；机器人在梯子上落后参考 10–20 cm，几乎抓不住（双手同时抓 ≈ 0%）。099b36c 的 near 原来"抓住后保持到标签关闭"，而参考标签换杆时通常没有松手帧，m27000 回放里双手锁死在低横杆 2.5 s 以上，所以有了 0b08a93。
- 开关 / 默认：当时默认仍是 label，12-03 由 4cfa351 改成 near。
- 验证：同一个 m27000 策略换上 0b08a93，骨盆最高 +0.21 m（原 +0.08），脚抬 0.36 m（原 0.29）。

### 2026-12-02

#### replay_episodes --ref-pd（8975321）
- 改动：不用策略，每步把 PD 目标设成参考关节角（无前馈、根不驱动），带任务的抓握，用来测片段在仿真里能不能走通。
- 原因：想独立于策略判断 RP1 梯子片段是否可爬。
- 结果：平地片段也 1.1 s 就倒，**这个测试分辨不了可行性**，不要再用它下结论。可行性改用 `ladder/mount_feasibility.py`（逆动力学）。

#### diag_wm_grasp：按抓握状态拆世界模型误差（ab9a2d4）
- 改动：加载 checkpoint，用当前策略采真实转移，记录每步的抓握状态/力/杆，再按 wm_update 的方式滚世界模型，按窗口类别（梯子上挂住/能抓没挂/抓放切换/其他来源）输出误差；岭回归探针算"抓握力能解释多少单步残差"。
- 原因：代码审查发现抓握开关/锚点不在世界模型输入和策略观测里，怀疑这是梯子上世界模型误差大的原因。
- 结果：v15 m9721 上梯子窗口误差是非梯子的 5–7 倍，但抓握力只解释约 1.5% 的残差，**不是主因**；误差大头在根姿态、关节位置和腿部速度。

#### 统一失败判定 failure.py（6130c3d）
- 改动：失败判定原来写了三遍（env 终止项、想象里的硬/软终止、eval_tracker 自己的 --xy-max/--z-tol），现在都从 `tasks/acp/mdp/failure.py` 来：每一项是"误差/阈值"，比值 > 1 即失败。eval_tracker 在两种模式下都用同一套失败项，robust 的 success = 片段播完且没有触发失败；去掉 `--xy-max`、`--z-tol`、`success_z`。
- 原因：三处口径不一致（例如 eval_tracker 的 success_z 用 0.25 m，训练用 0.5 m），训练统计和评测结果对不上。
- 开关 / 默认：无新开关，阈值仍由 `ACP_EVAL_TERMS` / `ACP_EVAL_Z` 决定。**6130c3d 之后的 eval_tracker 结果不能直接和之前的比。**
- 验证：CPU 上 20000 个随机状态，每一项触发情况和以前完全一致，想象里的最大比值误差 < 7e-7。

#### 训练集 v16：stairs_v1 权重减半（63957be）
- 改动：`MOTION_FOLDER` → `..._amassstairs_v16`：和 v15 完全相同的片段和地形，只把 stairs_v1 每段权重 1.762 → 0.881（占比 4.5% → 2.3%）。
- 原因：stairs_v1（BONES-SEED 规则楼梯）踏面 17.4/18.8 cm，比 RP1 脚底 23 cm 短：参考里脚底在台阶上的比例中位只有 72%，上楼脚跟悬空、下楼脚尖悬空。用户决定不改地形，只降权重。
- 验证：数据集在 5090D-4，已打包 .tar.zst。

#### stepstones_rect：每块石头变成一个矩形（c047072）
- 改动：由几块相接的盒子拼成的石头（L 形、T 形、台阶形）换成踩踏面高度上的外接矩形，再放大到 1.2 倍面积，石头间距至少 0.20 m。`stepstones_v10` → `stepstones_v11`（37 段，8 块石头被合并）。
- 原因：拼接石头的缝和窄条会让脚踩空。

#### 高度终止（e6c0d1a、41d4d57、1e21479）
- 改动：e6c0d1a 让 eval_tracker 报告片段结束时的骨盆高度误差、爬升比例（climb ratio）和 success_z。41d4d57：`ACP_EVAL_TERMS` 下 `base_pos_too_far` 只看高度、阈值 1.0 m，新增 `clip_end_z_far`（片段播完时骨盆高度差 ≥ 0.5 m 算失败）；三个阶段、想象的硬/软终止、reset bins 的失败标记都跟着改。1e21479 把 `clip_end_z_far` 改成 0.25 m。
- 原因：原来的评测终止只看水平误差，机器人停在梯子/楼梯/箱子底下也能"成功"：v14 训练统计里梯子 45% 不失败，评测爬梯 0%；Stage 1 m30000 所有上行片段 0/32。0.5 m 仍不够：box50 上箱参考骨盆只升 0.33–0.47 m、AMASS 上楼 0.55 m，所以改到 0.25 m；平地类片段从任何起点出发的剩余高度变化都不在 0.25–0.35 m，不会误判。
- 开关 / 默认：默认开；`ACP_EVAL_Z=0` 恢复只看水平。
- 验证：4090-9 冒烟测试 smoke_zterm*/smoke_zend03 通过。

#### Stage 1 / Stage 2 回合上限 26 s（1cc2c2d、e1fcbef）
- 改动：RP1 Stage 2 回合上限 20 → 26 s，Stage 1 10 → 26 s；planner 记录长度跟着上限走。
- 原因：Stage 2 的 planner hindsight 标签只来自"从片段前 10% 开始、走到 90%"的回合；v14 有 25 段梯子长于 20 s（最长 24.5 s），20 s 上限下梯子几乎没有 planner 标签。Stage 1 的 10 s 也从来不能连续跟踪超过 10 s。

#### Stage 3 地形调整：梯子范围、去掉 getup、梯子每级只差横档数（1851809、affd3ae、dc96482）
- 改动：1851809 把 Stage 3 梯子的平台高度、角度、横档间距调到 ladder_v5 参考数据的范围。affd3ae 训练场地去掉 getup 地形（16 类）。dc96482 每一级都是同一架梯子（65°、横档距 0.26 m、最低横档 0.17 m、扶手高出平台 1.0 m），第 l 级有 6 + l 根横档，平台 1.58 m（L0）到 3.70 m（L9）。
- 原因：原来的 Stage 3 梯子和参考数据不重叠；v9 以后的训练数据里已经没有起身动作；用户决定梯子难度只体现在"爬得更多、更高"，而不是换一架梯子或更难的登顶。
- 验证：check_goal_terrains 通过。dc96482 让 vault 地形格的随机抽样也变了。

#### 训练集 v15：去掉 5 段跪地/深蹲 LAFAN（bf6009e）
- 改动：`MOTION_FOLDER` → `..._amassstairs_v15` = v14 去掉 lafan_walk2_subject3_seg14/15、walk3_subject3_seg15/16/17，LAFAN 总占比仍 22.7%，共 595 段。
- 原因：参考穿模视频显示这 5 段膝盖/小腿在 66–100% 的帧里陷进地面 5–13 cm（用户 12-02 决定剔除）。

#### 用户要求的改动默认开启；三阶段失败口径统一；Stage 3 冻结目标修复（d377327、1ec18ae）
- 改动：d377327：`ACP_EVAL_TERMS`、`ACP_CONTACT_TARGET=surface`、`ACP_PLANNED_CONTACT=surface` 都改为默认开。1ec18ae：`ACP_EVAL_TERMS` 作用到 Stage 1/2/3（Stage 3 只作用于参考 env）；修复 `ACP_PLANNED_CONTACT=surface` 的冻结落点在 Stage 3 从不推进（只在 sync_env_reward 里推进，Stage 3 不调用），改成在 collect 里每步推进。
- 原因：用户要求自己提出的改动不设环境变量就生效；Stage 3 的冻结目标全空是 bug。
- 开关 / 默认：评测或续训 d377327 之前的 run 要显式设 `ACP_EVAL_TERMS=0 ACP_CONTACT_TARGET=link ACP_PLANNED_CONTACT=legacy`。
- 验证：修复后，起点就在接触中的脚有 77–95% 带冻结目标。

#### 梯子数据 v10 定稿，训练集 v14；Stage 3 梯子同步（5428d1f、9826c20、34e30ae、0bf7a10）
- 改动：5428d1f（v10）用 `top_stair.py` 像上楼梯一样合成"从梯子跨上平台"，替代倒放下梯动作；9826c20 定稿 lean20/25/30/25_s08 四组（`rp1_ladder_stair_*`，训练形式 `acp_motions_rp1_ladder_v5`，28 段，去掉 35°/40° 组），README 和 .tar.zst 放在 5090D-4 和 NAS；34e30ae `MOTION_FOLDER` → `..._amassstairs_v14`（ladder_v2 换成 ladder_v5，梯子仍占 15.2%，600 段）。0bf7a10：Stage 3 梯子按 v10 数据的样子造（扶手高出平台 1 m、平台顶替一根横档），抓握吸附距离 4 → 6 cm，RP1 默认 `ACP_GRASP=1`。
- 原因：v9 的登顶是把下梯动作倒放再刚性转正，骨盆被拖 27–61 cm、躯干弯 63–76°、平台上转身约 155°；v10 登顶的转身降到 ≤ 17°、关节速度 p95 降到 100–124°/s。4 cm 吸附距离下 10–40% 的参考握杆永远吸不上。
- 验证：fix_start_glitch 0 失败，check_tile_fit 通过；check_goal_grasp 全部 PASS。

#### 梯子 v9 和 BONES-SEED 梯子（cdf7b48、5689caa、9bcf747）
- 改动：v9 用 `mount_stair.py` 合成"站定 → 双手抓杆 → 像上台阶一样踩上第一根横档"的上梯动作，平台离梯子更近；5689caa 让它在各个倾角都能成功（49 段里 42 段达标、5 段剔除）。9bcf747：50 段 BONES-SEED 梯子动作用 hhtools 重定向到 RP1，梯子按手脚接触拟合，不做 IK 修复。
- 原因：v7 的参考人不停步直接冲向梯子，领先脚以约 1 m/s 跨 0.6 m 踩上第一根横档，机器人很难跟。

#### yzq RP1 parkour 库转 ACP（d5b5f5f 12-01 23:30、e32fef8）
- 改动：`parkour_lib_to_pm` 把 yzq 的 PartyMimic RP1 parkour 片段（120 Hz、terrain.json 箱子）转成 50 Hz、沿 +x 前进的片段供 `partymimic_to_acp` 使用；`--fit-boxes` 改读整条未切的重定向输出，按高度场每块平顶区域拟合一个箱子。
- 原因：切好的片段把过箱的帧几乎全部切掉了。产物见 `docs/datasets/vault.md`。

### 2026-12-01

#### Stage 3 目标朝向 = 前进方向 ±0.5 rad（67beaf0）
- 改动：`GoalTile.heading_any` 默认 False，所有地形（平台、四种楼梯、箱子、getup 等）的目标朝向都在前进方向 ±0.5 rad 内采样，不再在 ±π 内均匀采样。
- 原因：均匀朝向时策略提前转到目标朝向，然后倒着、侧着走到目标（move2goal 只看朝目标的速度，不管身体朝向）。

#### Stage 3 goal env 在梯子上可以腕部吸附（29aa975）
- 改动：梯子地形格（`GraspCfg.goal_bar_types`，默认 ("ladder",)）上，goal env 的每只手都可以吸附到离抓握点最近的横杆/扶手，吸附/保持/滑脱规则和参考 env 相同；抓住后只会因滑脱松手。新日志 `grasp/goal_held_frac` 等。
- 原因：抓握的资格来自参考手标签，goal env 没有参考，所以 Stage 3 到达目标的 env 原来在梯子上根本抓不了杆。
- 验证：check_goal_grasp 全部 PASS。

#### track_planned_contact 的 surface 形式（4a3aad7）
- 改动：Stage 2/3：没接触的部位拉向 planner 给的下一次接触点，接触中的部位拉向"冻结的落点"（离地前最后一次的目标），每个部位单独一个核，误差算到连杆碰撞体表面，σ 0.2 m。
- 原因：原论文的项（连杆原点到地形点、一个核、σ 1 m）在 Stage 3 全程约 0.95，几乎没有梯度，却是 goal env 唯一的落脚信号；不冻结直接收紧 σ 会把支撑脚、握杆的手提前拉走（照参考做只有 0.37 分）。
- 开关 / 默认：`ACP_PLANNED_CONTACT=surface`（12-02 起默认），`legacy` 为原论文。`ACP_PLANNED_CONTACT_SIGMA` 改 σ。
- 验证：参考回放 legacy 均值 0.861、无冻结 surface 0.547、冻结 surface 0.843。设计文档 `scripts/acp/ladder/PLANNED_CONTACT_SURFACE.md`。

#### planner 预测接触点可视化（5c1704d、0e837ed）
- 改动：play/eval 视频里在 planner 预测的每个接触点（occupancy > 0.5）画红球。
- 开关 / 默认：play/eval 默认开，`ACP_SHOW_PLANNER_TARGETS=0` 关；训练不受影响。

#### Stage 3 已学地形回放（6fee87f）
- 改动：每次 reset，至少升过一级的 goal env 以 20% 概率在本类型已学会的低等级（[0, 最高等级-1] 均匀）跑一个回合，这个回合不更新课程。
- 原因：课程升级后旧等级会遗忘。
- 开关 / 默认：默认 0.2，`ACP_S3_RETENTION=<概率>`，`0/off` 关闭。eval_goal 不受影响。
- 验证：check_stage3 通过；rp1_ctt_surface_v11_s1 Stage 3 续训 200 次迭代（存档+读档）正常。

#### 训练集 v13：梅花桩改成坑上的石柱并放大（f161dbc 11-30、2d71615、1659ab8、0ccf3b0、54b666e）
- 改动：`stepstones_pit` 把石头之间的地面挖成 1.5 m 深坑（起点/终点平台保留）；`stepstones_grow` 把每块石头放大到至少两只 RP1 脚的面积，石头间距至少 0.20 m。`MOTION_FOLDER` → `..._amassstairs_v13`（梅花桩 stepstones_v10，其余同 v11，615 段）。
- 原因：原地形是在地面上放 5–12 cm 的石头，策略踩地面绕过石头也不会触发终止，算成功；AMASS 原始石头（中位 0.20 × 0.08 m）比 RP1 一只脚（0.23 × 0.08 m）还小。
- 事故：0ccf3b0 在一个过期 worktree 里提交，意外撤销了 5c1704d、d129f51、d929c14、32d007f 的改动，54b666e 恢复了它们，只保留 MOTION_FOLDER 的改动。教训见记忆"服务器上的过期副本"。

#### ACP_FALL_ONLY → ACP_EVAL_TERMS（1bdb12e、d929c14）
- 改动：1bdb12e 加了"只有摔倒才结束"的 Stage 1（`pelvis_fall`：骨盆低于 0.4 m 或倾斜 > 70°，参考本身很低/很斜时跟随参考）。d929c14 改成 `ACP_EVAL_TERMS=1`：Stage 1 的失败就是 eval_tracker robust 的失败——摔倒、骨盆水平误差 > 1.0 m、片段播完时离终点 ≥ 0.5 m（新增 `clip_end_xy_far`）；其他跟踪终止关闭。想象和 reset bins 同口径。
- 原因：contact-target 实验的回放显示只判摔倒时 parkour、平衡木能走完的更多；训练和评测应当用同一个失败标准。
- 开关 / 默认：当时默认关，12-02 由 d377327 改为默认开。

#### Stage 3 goal env 不再因 contact_violation / illegal_reset_contact 结束（9836834）
- 改动：这两个终止项只作用于参考 env；goal env 只因 goal_time_out / goal_fall 结束。
- 原因：getup 地形让 goal env 躺在地上开始，illegal_reset_contact 立刻结束回合；contact_violation 拿 goal env 用不到的参考片段比较，也会误判失败。getup 课程因此永远升不了级，而且想象里没有这两项。

#### planner 记录覆盖最长的成功回合（b1b0083）
- 改动：planner 的 EpisodeRecorder 原来只记前 500 步（10 s），而 Stage 2 回合上限已是 20 s；现在默认记 min(回合上限, 最长片段+1) 步（受 `planner_record_budget_gb` 6 GiB 限制），被截断的回合丢掉无法标注的尾部。
- 原因：16 s 的片段跟完也只有前 10 s 被标注，截断处之前的步还被错标成"前方无接触"。

#### Stage 3 梯子平台加高（d129f51）
- 改动：Stage 3 梯子平台高度 0.70–1.50 m → 1.20–2.00 m。
- 原因：0.70 m 和最高的 box_ascent 一样高，contact-target 的策略像爬箱子一样用手撑上去，根本不用横档，课程一直停在 0 级。（后来被 1851809、dc96482 进一步修改。）

#### Mixamo 梯子 _fix 集转 ACP（32d007f）
- 改动：`mixamo_ladder_raw_to_acp.py`：14 段 Mixamo 梯子修复集（28 自由度机器人空间 npz + terrain.json）转成 ACP 数据集 `acp_motions_rp1_ladder_v3`，梯子扶手是真的倾斜的，地形保留完整四元数。
- 验证：支撑脚间隙在 1 cm 以内、无穿模。

#### track_contact_target（bea947e、575cc38）
- 改动：所有任务新增一项"把每个接触部位拉向参考里该连杆的位置"（Stage 1 满权重，Stage 2 随 1-eta_rew 减弱，Stage 3 关闭），σ 0.2 m，权重 1.5。575cc38 加三种目标：link（参考连杆位置）、point（标注的地形接触点 vs 连杆原点）、surface（接触点到连杆碰撞体表面的距离）。
- 原因：手的接触学不会（梯子），原来只有 track_contact_label，漏接触不扣分。
- 开关 / 默认：`ACP_CONTACT_TARGET=link|point|surface`，12-02 起默认 surface。
- 验证：env 与想象目标一致、奖励差 ≤ 2e-5；参考状态下接触误差 link 0、point 6–16 cm、surface 0–1 cm。三种形式的消融见训练记录 `rp1_ctt_*`。

#### 训练集 v11：梅花桩用原始重定向，只修跳帧（0c71751、01b9f9e、ea34211）
- 改动：`repair_glitch_frames --no-ik` 只做速度尖峰插值和边缘裁剪，不做 IK；`stepstones_raw_to_acp.py` 把原始 hhtools 重定向转成 ACP（不重拟合地形）。`MOTION_FOLDER` → `..._amassstairs_v11`（梅花桩换成 stepstones_v7，37 段，615 段总计）。
- 原因：IK 修复改变了参考动作本身的关节角，用户决定保留原始重定向。

#### 训练集 v10：真实平衡木动捕（4d832dc、bfdf398、888a6c4、7ecc1ea、b82e33b）
- 改动：`beam_mocap.py` 把 KIT balance_on_beam / go_over_beam 真实梁上动捕的 hhtools 重定向转成 RP1 平衡木数据（梁按 RP1 落脚点重建、两侧是坑）；0.25 m 宽的 41 段进训练（beam_mocap_v1），其余 53 段需要更宽的梁，保留为 beam_mocap_wide_v1。`MOTION_FOLDER` → `..._amassstairs_v10` = v8，LAFAN 只留 walk1–4，beam_v3 换成 beam_mocap_v1，各来源占比同 v8。12-01 定稿。
- 原因：之前的平衡木是把平地直行强行收窄到 0.10 m 梁上，动作不真实。

#### 文档：手接触为什么学不会、高度扫描能否看到横杆（e38f7da、3443ad9）
- 内容：分析 v8_grasp_s1 m25000 上手接触奖励在想象里的梯度和脚的差别；实测 17×11 高度扫描在 92% 的握杆帧至少有一根射线打到被握的横杆（9×7 策略扫描 39%），"0.1 m 网格看不到细杆"的猜测基本不成立。

#### 梯子 mount_synth 小修（944520e、b8a7524）
- 改动：合成上梯时把站立点从梯子往后推，让第一步像上台阶而不是小跳；render_compare `--no-overlay` 不画遮挡脚的文字框。

### 2026-11-30

#### 按终止项记录回合结束原因（d940510）
- 改动：日志加 `sim/term/<终止项>` 和 `sim/term/<终止项>/<片段类别>`。
- 原因：只有"失败比例"看不出梯子、LAFAN 是被哪一项终止的。

#### widen_beam（7d3b52d）
- 改动：把平衡木片段的梁宽统一设成 `--width`，beam_v3 → beam_v4（0.24 m，约 3 只脚宽）。

#### 手指抓握的几个崩溃修复（625dea7、a95ff31、fd8d135）
- 改动：apply_finger_grasp 可重复调用（手传感器被加两次导致建场景失败）；finger_ids 用 tensor（形状不匹配崩溃）；class_to_dict 支持 functools.partial（配置导出崩溃）。
- 原因：`rp1_acp_v8_grasp_s1`（ACP_GRASP=finger）启动时依次碰到这三个崩溃。

#### 训练集 v8 定稿（0a6d1b9）
- 改动：`MOTION_FOLDER` → `..._amassstairs_v8` = v4 + 各来源的开头跳帧和速度尖峰修复（stepstones v4、parkour v3、box50 v2、beam v3、amass_stairs v3；ladder_v2 不变），LAFAN 去掉 dance/fight/fightAndSports/obstacles（887 → 526 段，总权重不变）。
- 原因：回放发现重定向跳帧会在 reset 时把机器人踢飞；LAFAN 的这几类动作不需要，obstacles 的障碍物也没有还原（用户 11-30 决定）。用户审阅后定稿。

#### foot_pos_too_far 改到骨盆 yaw 系（a57603f）
- 改动：RP1 Stage 1/2/3 的 `feet_far_from_ref` 用 frame="pelvis"：每只脚相对自己骨盆、在骨盆 yaw 系里比较，阈值仍 0.5 m；想象同口径。G1 不变。
- 原因：世界系下骨盆滞后 0.1–0.3 s 加航向漂移（约占误差 54%）让大部分 LAFAN 回合被终止，其实腿在跟；只看骨盆系，触发时只有 9% 超过 0.5 m。全局漂移仍由 base_xy_too_far（0.5 m）管。

#### FingerGrasp 触发距离放宽到 15 cm（43a2668）
- 原因：梯子参考的 IK 是按 24 自由度腕部胶囊做的，DH116S 手的抓握中心要再往外约 18 cm，参考标注握杆的帧里抓握中心离横杆中位 11–12 cm，1 cm 的触发距离 0% 能触发。根本修复（按抓握中心重新 pin）还没做。

#### Mixamo 梯子 FBX 重定向（333228a、63094ea、f856273、c3c2dda、ad09721）
- 改动：4 个 Mixamo FBX → GLB → hhtools 50 Hz NPZ → RP1；`rest_prepend.py` 用真正的静止姿态做源姿态（原来手肘约 50° 太直）；`calib_glb_hinge.py` 修正大臂旋转；`hip_bend_preset.py` 让 RP1 用髋前倾代替缺失的腰俯仰（躯干前倾误差从 ±16–24° 降到 ±1.4°）。
- 产物：`4090-9:/data/miku/datasets/acp_rp1_work/ladder_mixamo/`，原始 FBX 现在在 `raw/mixamo_ladder_fbx_20261130/`。

#### add urdf（3990c06）
- 用户提交，内容见该 commit。

### 2026-11-29

#### DH116S 手指抓握 FingerGrasp（7e2e78e、879b69d、76d1d83、98aaa58、9e87efb、73190e8、58984c4、9fd4f9a）
- 改动：生成 RP1 24 自由度 + DH116S 手的模型和单独的手 XML；梯子数据 v8 按抓握中心 pin 手；FingerGrasp 把手焊接到腕部，抓握中心接近参考握的横杆时闭合、参考松手时张开（高增益，二值抓握）；回放记录手指指令和弯曲；hand_reach_check 比较手和腕部胶囊的穿模；finger_physics_test 台架测试（2–20 kg 悬挂都能抓住）。
- 开关 / 默认：`ACP_GRASP=finger`，默认不开。

#### 外力抓握（f283b21、02361b6、30d8ee5、b34f115、94ebe5b）
- 改动：RP1 手是胶囊，只能推不能拉。`tasks/acp/grasp.py` 在每个物理子步前用 xfrc_applied 加一个限幅弹簧阻尼（k 10000 N/m、单手 ≤ 250 N）：参考手标签在、且手在那根杆 4 cm 内、速度 < 0.5 m/s 时吸附；标签关/换杆/被拉开 > 6 cm 时松开。日志 `grasp/*`；回放和渲染能画出抓握和握力；mount_feasibility 加 graspcap 模式。
- 原因：拉不住横杆是 Stage 1 爬梯失败的最大原因。
- 开关 / 默认：94ebe5b 改为默认关（当时打算用手指抓握替代），`ACP_GRASP=1` 开；12-02 由 0bf7a10 改回 RP1 默认开。

#### LAFAN 障碍物还原（4343d27、462f397、c964a4d、5d7ae7b）
- 改动：从 RP1 动作反推 LAFAN obstacles take 里的障碍物（lafan_v5），并做对比渲染。
- 结果：用户 11-30 决定不用，LAFAN obstacles 类直接剔除（见 v8）。

#### 梯子数据 v6–v7 和训练集 v4（cfb78f3、746d08b、4203713、4311957、cdd96b0、5e9ff0b、a92610a、2050413、f57cddb、eb30600、ede5b77、4324d3a、0b7ddec、e34c2d6、6ef3e98、b2a36ad 等）
- 改动：梯子顶部加平台和跨上平台的动作（ladder_v2，43 段，7 组倾角），`MOTION_FOLDER` → `..._amassstairs_v4`；v6/v7 修了换手重叠、脚在横杆上方、膝盖靠弯腿而不是转大腿躲横杆、第一根横档放到 0.15–0.22 m 等；新增 ladder_qa、mount_feasibility（逆动力学可行性）、feas_report、render_compare 等检查工具。
- 原因：v1 的梯子爬到顶就结束，没有登顶；v5 的手经常悬空、膝盖穿杆、第一根横档在膝盖高度。

#### 重定向跳帧修复（407e23f、867e23f、7302477、61f8f25、ecfbc63、c4aeb3b、6e24600）
- 改动：`fix_start_glitch` 检查/裁掉片段开头的重定向预热（第 0→1 帧跳变）；`repair_glitch_frames` 修整段中的单帧尖峰和支撑脚瞬移（钉住支撑脚 + 插值 + 慢启动，可选不用 IK）；`compare_videos` 对比修复前后；`merge_datasets --link/--exclude`、`split_holdout --takes-from` 让新版本数据保持同样的留出 take。
- 原因：reset 用起始帧的参考速度，开头跳变会把机器人一开局踢飞（KIT 梅花桩去掉前 6 帧后成功率 0.03 → 0.68）；EKUT 片段中间也有 hhtools 求解器造成的跳帧。
- 结果：生成训练集 v5–v7（未定稿），最后形成 v8。

#### 失败回放和分析工具（26b2719、403f438、a967ca1、1634502、0ba2449、8f2b099、1e6714a、367d661、695d72c）
- 改动：`replay_episodes`（`--free` 只在摔倒时结束、`--start-times` 从片段中间开始、`--extra` 记录接触力/力矩等）和 `render_replay`（终止误差、局部窗口、俯视、误差分解）；`foot_error` 把 foot_pos_too_far 拆成全局漂移/局部姿态/高度，并算"换一种终止规则会有多少成功"。
- 原因：需要看清 Stage 1 的失败是怎么发生的。

#### Stage 2 planner 回放显存上限（428efb1）；eval_tracker 只加载策略（b620f36）
- 改动：planner 回放每个片段一个环，1307 段 RP1 片段在 Stage 2 涨到 24 GiB，在第 1001 次迭代切换策略图时 OOM；改成 fp16 存储 + `planner_ref_budget_gb`（默认 4 GiB）+ 释放旧图显存。eval_tracker 的 paper 模式关了 DR，读 sidecar 会报错，改为只加载 actor。
- 验证：5090D-3 测试通过，启动日志里有 `rings x 1622 samples ... = 4.00 GiB`。

### 2026-11-28

#### 高度图建图用 4 个线程（524ba19）
- 改动：build_heightmap 的线程数从 CPU 核数改成 4。
- 原因：128 线程时 GIL 争用让速度降到约 16k 射线/s，RP1 Stage 3 第一次建图超过 100 分钟；4 线程约 140k/s，约 12 分钟。结果不变。

#### reset bins 按片段权重采样（8df1030）
- 改动：RP1 Stage 1/2 的 ReturnSampler 按片段权重分配采样（`return_clip_weights`）；日志按来源数据集统计。
- 原因：原来的 bins 忽略了片段权重，各来源按时长被采样：v3 里 LAFAN 占约 79% 的起点（应为 22.7%），梯子/梅花桩/parkour/平衡木各只有 2–3%。

#### train_pipeline.sh 和 SIGTERM 存 checkpoint（a2c7a06）
- 改动：收到 SIGTERM 时在本次迭代结束后存 model 和 acp_state 再退出；`train_pipeline.sh` 把 Stage 1 → 2 → 3 串起来，重跑同一目录会跳过已完成阶段、从最新 checkpoint 续。
- 原因：训练要能被挤走后迁移、续训。
- 验证：5090D-4 冒烟（60/30/30 次迭代，中途 SIGTERM 续训）通过。

#### 留出集拆分、ACP_DATASET、eval_goal（98b8d48、b41f9ee、65664e1）
- 改动：`split_holdout.py` 每个来源按 take 留出约 15%，训练部分按来源重新缩放权重；G1/RP1 任务读 `ACP_DATASET` 环境变量（不设则用 MOTION_FOLDER）；`eval_goal.py` 按地形类型 × 等级统计 Stage 3 到达目标的成功率（paper/robust 两种模式）。
- 原因：要测泛化（是否在记轨迹），并能在不改代码的情况下换数据集训练/评测。

#### 逐个加入数据来源（4227bb9、fdd219d、3f23f5b、c839ab5、232f5c9、62667e4、ca7c3cf、0b76229、0b49f00、bb29527、5ff45ca、63c6b9a、04503ec、db55c1f、1979aeb、1ef9f90、d106aec 等）
- 改动：训练集依次加入梅花桩 stepstones_v1、getup_v1（后来不训练）、LAFAN（30%）、梯子 ladder_v1（32 段）、平衡木 beam_v1/v2、AMASS 开放式楼梯 amass_stairs_v2；`db55c1f` 重新平衡各来源占比（amass_stairs 10.6、LAFAN 22.7、box50 6.1、stepstones 15.2、stairs 4.5、beam 10.6、ladder 15.2、parkour 15.2%）；`split_lafan` 把 LAFAN 整条 take 切成 4.9–26.7 s 的片段（Stage 3 要求片段短于 120 s 回合）。最终 `..._amassstairs_v3`（1307 段）。
- 原因：从只有箱子撑越扩展到多种地形。每一版的详细组成见 `docs/datasets/training_mix.md` 和各场景文件。

### 2026-11-27 及以前

#### RP1 Stage 3、PartyMimic 数据转换、parkour+box50+stairs（11-27：5dbd3e4、8948eb1、aa95b35、2773074、2c50320、691601f）
- RP1 Stage 3 任务（`Instinct-ACP-Stage3-RP1-v1`），Stage 3 代码改成按机器人取尺寸和连杆名；`partymimic_to_acp` 把 I-supermimic 的 RP1 片段（带还原的箱子）转成 ACP 格式；`merge_datasets` 合并多个数据集；训练集变成 parkour + box50 + stairs_v1。check_stage3 在 4090-4 通过。

#### 高度扫描软边梯度（11-26：88402a8）
- 精确射线扫描对水平位置没有梯度；`--agent.scan-soft-gradient w` 用 ±w/2 处的中心差分给梯度，数值不变。默认关。

#### 移植到 RP1（11-15～11-16：f2ed191、f8ef11d、6236f31、940539f、6517984、768025f、78cd6dc、ad3efef、41f7fcc、a3e335e）
- RP1 24 自由度模型（模型文件按固定提交下载，不进仓库）、按机器人的连杆名配置（robot_profile）、RP1 Stage 1/2 任务、SuperMimic runner 支持任意关节数；扫描 STL 转盒子地形、腿部/手臂 IK 修穿模、R2R 转换；训练集换成 hhtools parkour 箱子撑越 parkour_v1。

#### ACP 复现（11-05～11-12：9e0a58e、3bbb0d8、8e88009、dffed02、4846ba9、9573809、171e83c、b7ed7ac 等）
- ACP 的 MDP、planner、SuperMimic runner 和脚本；对齐官方 HybridRobotics/supermimic（世界模型、Muon 优化、critic、软终止、ReturnSampler），CUDA graph 加速；默认配置即推荐配置，`instinct-train <任务>` 一条命令训练。

#### SuperMimic 世界模型训练器（10-23～10-30：f91daa6 至 03563ee）
- 感知 shadowing 任务用 SuperMimic（世界模型 + 想象 BPTT，不用 PPO）训练；视觉有 latent 和 render 两种方法（render 用 mujoco_warp 光线投射渲染预测状态的深度图），8000 次迭代成功率约 95–97%。

---

## 二、训练 / 评测记录

#### KLT-S3TIGHT-G1：S3 收紧 climb_over / ladder 的老师锚 δ，三组各 6000 次（2026-12-17 02:04 起，5090D-17 GPU1 / GPU2 / GPU3）
- 代码：bdf4dea（worktree `/data/miku/work/InstinctMJ-KLT-S3TIGHT-G1`，climb_over 箱高 0.55 → 1.00 m）；数据：sets/g1_main/v10；起点：KLT-SCAN-G1 C 线 S2 m10000（`rp1AcpStage2V1_KLT-SCAN-G1-C/2026-12-16_10-43-55_rp1AcpStage2V1_stage2_GPU0`）；任务 `Instinct-ACP-Stage3-RP1-v1`，seed 1，2048 envs，6000 次，每 500 次存一个 checkpoint。脚本 `/data/miku/work/klt_s3tight_line.sh <ctrl|tight|tightEO>`（先清掉全部 `ACP_*`，开关只给训练命令，评测只带数据集）。
- 三组共同的开关：`ACP_KL_TEACHER` = S1 m36000（`exp/KLT-SCAN-G1/S1_FINAL`）、`ACP_KL_CLIP_W=exp/KLT-SCAN-G1/teacher_clip_w.tsv`、`ACP_KL_PROBE=0.05`、`ACP_KL_REF=on`、`ACP_PLANNER_KL=on`。各组不同的：

| 组 | 卡 | `ACP_KL_PLAN` | `eta_obs_max` | `ACP_LABEL_KEEP` | run |
|---|---|---|---|---|---|
| ctrl | GPU1 | `on`（climb_over δ 0.97、ladder δ 1.81） | 1.0（`--agent.eta-obs-max 1.0`） | 0（`track_contact_label` 权重 0） | `rp1AcpStage3V1_KLT-S3TIGHT-G1-ctrl/2026-12-17_02-04-16_rp1AcpStage3V1_stage3_GPU1` |
| tight | GPU2 | `on,climb_over:0.30,ladder:0.50` | 1.0 | 0 | `rp1AcpStage3V1_KLT-S3TIGHT-G1-tight/2026-12-17_02-04-38_rp1AcpStage3V1_stage3_GPU2` |
| tightEO | GPU3 | `on,climb_over:0.30,ladder:0.50` | 0.75（代码默认） | 开（代码默认，`track_contact_label` 权重 5） | `rp1AcpStage3V1_KLT-S3TIGHT-G1-tightEO/2026-12-17_02-05-00_rp1AcpStage3V1_stage3_GPU3` |

  - ctrl 的开关和 KLT-SCAN-G1 的 C·anc S3 相同，区别是箱高（新 0.55 → 1.00 m）和迭代数（6000 对 8000）。其余 goal 地形三组都用 `GOAL_DELTA`，getup 不锚。规划器锚 λ 1.0 → 0.1（3000 次起、5000 次内），beam / stepping_stones 权重 0，和 C·anc 相同。
  - δ 0.30 / 0.50（加力线 D 0.45 / 0.75）是起点，不是标定出来的值。依据：旧 C·anc m8000 末段训练日志的 D 是 climb_over 0.62、ladder 1.49，goal 各地形的 λ 全在下限 0.0023；kl_probe 在新箱高上量到 climb_over 均值 D 0.88（C·anc）/ 0.50（A·def）。
- 验证什么：
  - δ 收紧后 climb_over / ladder 的 goal λ 是否离开下限、有没有顶到上限 2.3，D 是否降到加力线以下。
  - 动作是否更接近 S1（D 和视频），以及代价：climb_over / ladder 分级成功率、clean / low / retreat、课程等级，其它 goal 地形有没有被带低。
  - tightEO：收紧的 δ 加上 EO75（参考环境 75 % 观测规划器命令 + 保留 `track_contact_label`）相对 tight 的差别。
  - ctrl：新箱高上的对照。旧 C·anc 是旧箱高训练的，不能直接和 tight 比。
- 冒烟（02:00 前，debug 模式，30 次 + 小规模评测，`debug/20261217_klt_s3tight_smoke/`）：tight、tightEO 训练和 6 项评测全部跑通，0 个失败；ctrl 没有单独冒烟（和 tight 只差 δ 字符串）。
- 评测（训练结束后同一张卡上自动跑，m3000 和 m6000）：`eval_goal.py` L0–L3 × 64 回合（`terrain/paper_seed0.json`）；climb_over + ladder 全 10 级 × 100 回合（`terrain/climb_ladder.json`，含 clean / low / retreat）；`evaluate_all.py` 64 回合；`eval_tracker.py` 参考目标 16 回合；gait_diag；foot_precision。产物 `exp/KLT-S3TIGHT-G1/eval/s3<组>_m<迭代>/`，日志 `exp/KLT-S3TIGHT-G1/logs/s3tight_<组>.log` 和 `logs/pipeline/<组>.log`。
- 结果（训练 12-17 02:04 – 04:25 左右，约 0.73 it/s；流水线评测随后在同一张卡上自动跑；全等级评测 12-17 12:56–13:11 在 GPU0 / GPU3 补跑；tight m6000 的追加赛道评测 12-17 11:10–12:42）。完整报告：`docs/plans/klt_s3tight_g1.md`。
  - 训练中的锚：tight 的 climb_over goal λ 约第 1000 次起升到 0.074，D 0.34–0.40（加力线 0.45）；ladder goal λ 约第 3500 次起 0.074，D 0.49–0.69（加力线 0.75）；其余 goal 地形的 λ 在下限 0.0023；没有 λ 顶到上限 2.3，锚梯度占比 (a) 0.06–0.08、(b) 0.03–0.04。ctrl 的 goal λ 全程在下限，第 6000 次 D 是 climb_over 1.04、ladder 1.27。tightEO 的 climb_over λ 没离开下限（D 0.32–0.43），ladder λ 升到 0.15。
  - 课程等级（第 6000 次，goal 环境平均）：tight stairs_up 1.46、stairs_down 1.42、gap 2.62、beam 0.0、ladder 0.30、stepping_stones 0.20、climb_over 2.07、getup 2.74，平均 1.10（ctrl 1.12，tightEO 1.18）。beam 三组都停在 0。
  - 全部 8 类 × 10 级 × 100 回合（`eval_goal.py <m6000> --episodes 100 --num-envs 1024`，paper 模式，arena seed 0，出生点障碍前 0.5 m，bdf4dea；`eval/s3<组>_m6000/terrain/all_levels.json`）。tight m6000 的 success %：

| 地形 | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | 平均 | L50 | L80 | fall 平均 | clean 平均 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stairs_up | 100 | 99 | 97 | 86 | 98 | 96 | 86 | 2 | 0 | 0 | 66.4 | 6 | 6 | 33.5 | 66.4 |
| stairs_down | 100 | 100 | 100 | 99 | 100 | 87 | 87 | 65 | 33 | 23 | 79.4 | 7 | 6 | 20.6 | 79.4 |
| gap | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 95 | 34 | 92.9 | 8 | 8 | 7.1 | 92.6 |
| beam | 75 | 71 | 72 | 57 | 56 | 56 | 53 | 45 | 42 | 31 | 55.8 | 6 | -1 | 44.2 | 55.8 |
| ladder | 61 | 60 | 51 | 55 | 44 | 48 | 38 | 33 | 33 | 42 | 46.5 | 3 | -1 | 14.9 | 46.5 |
| stepping_stones | 83 | 75 | 22 | 55 | 18 | 20 | 6 | 0 | 0 | 0 | 27.9 | 1 | 0 | 72.1 | 27.9 |
| climb_over | 99 | 99 | 95 | 95 | 54 | 14 | 0 | 0 | 0 | 0 | 45.6 | 4 | 3 | 0.0 | 44.2 |
| getup | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100.0 | 9 | 9 | 0.0 | 0.0 |
| **80 格平均** | 89.8 | 88.0 | 79.6 | 80.9 | 71.2 | 65.1 | 58.7 | 43.1 | 37.9 | 28.7 | **64.3** | | | 24.1 | 51.6 |

  - 三组 m6000 各地形 10 级平均 success %：

| 地形 | tight | ctrl | tightEO | tight − ctrl | tight fall | ctrl fall | tightEO fall |
|---|---:|---:|---:|---:|---:|---:|---:|
| stairs_up | 66.4 | 64.8 | 65.2 | +1.6 | 33.5 | 34.9 | 34.7 |
| stairs_down | 79.4 | 88.9 | 72.0 | -9.5 | 20.6 | 11.1 | 28.0 |
| gap | 92.9 | 99.0 | 90.4 | -6.1 | 7.1 | 1.0 | 9.5 |
| beam | 55.8 | 27.5 | 10.0 | +28.3 | 44.2 | 72.5 | 89.8 |
| ladder | 46.5 | 44.6 | 31.2 | +1.9 | 14.9 | 23.7 | 33.1 |
| stepping_stones | 27.9 | 11.1 | 22.7 | +16.8 | 72.1 | 88.9 | 77.3 |
| climb_over | 45.6 | 47.8 | 44.0 | -2.2 | 0.0 | 0.1 | 0.0 |
| getup | 100.0 | 100.0 | 100.0 | +0.0 | 0.0 | 0.0 | 0.0 |
| **80 格平均** | **64.3** | 60.5 | 54.4 | +3.8 | 24.1 | 29.0 | 34.1 |
| clean（80 格平均） | 51.6 | 47.2 | 41.3 | +4.4 | | | |
| L0–L3 平均 | 84.6 | 76.5 | 74.1 | +8.1 | | | |
| L4–L6 平均 | 65.0 | 61.7 | 54.4 | +3.4 | | | |
| L7–L9 平均 | 36.6 | 37.9 | 28.3 | -1.3 | | | |

  - 流水线评测（m6000）：L0–L3 × 64 回合总体 success tight 0.869（fall 0.097）、ctrl 0.765（0.186）、tightEO 0.749（0.217）；tight m3000 0.749。climb_over + ladder 全等级：tight ladder 52.7 % / climb_over 46.3 %，ctrl 41.1 % / 45.2 %，tightEO 30.2 % / 45.2 %。串联赛道（全 L0，64 回合）完成率 tight 0.406、ctrl 0.328、tightEO 0.0。参考目标跟踪 success / strict：tight 0.826 / 0.740，ctrl 0.795 / 0.684，tightEO 0.715 / 0.644（S1 老师 0.87）。
  - tight m6000 追加赛道评测（各 200 回合）：各段取训练到过的最高级（`course_maxlv200`）完成率 0.51，ladder L1 段 0.66；`ladder_L9` 单段 0.44；`climb_over_L0` 单段 1.00（L0 赛道里接在 gap 后面是 0.625）。
- 结论：
  - tight m6000 是三组里总体最好的 checkpoint，也是当前最好的 S3 checkpoint：`rp1AcpStage3V1_KLT-S3TIGHT-G1-tight/2026-12-17_02-04-38_rp1AcpStage3V1_stage3_GPU2/model_6000.pt`。
  - 收紧 δ 后锚按设计起作用（λ 离开下限、D 降到加力线以下、没顶到上限）。climb_over 的低箱更稳更干净（L0–L3 success 97.0 % 对 ctrl 85.5 %，clean 94.5 % 对 75.8 %），ladder 摔倒少（14.9 % 对 23.7 %）。代价：0.75 / 0.80 m 的箱子比 ctrl 差（54 / 14 % 对 79 / 54 %）。
  - tight 不是每个地形都最好：stairs_down（−9.5）、gap（−6.1，差在 L9）低于 ctrl；beam（+28.3）、stepping_stones（+16.8）高于 ctrl，但这些地形的 δ 没改、λ 两组都在下限，单 seed 分不清是间接作用还是训练波动。L7–L9 平均 tight 36.6 % 对 ctrl 37.9 %，没有优势。
  - tightEO 更差（beam 10.0 %，ladder 31.2 %，赛道 0）：收紧的 δ 不需要再叠加 EO75。
  - 课程只到 L0–L3，高等级的结果是外推。没验证：只有 seed 1；δ 0.30 / 0.50 没标定；ladder 在两次评测里平均差 6.2 个点（52.7 % 对 46.5 %）、赛道内 climb_over L0 0.625 对单独 1.00，原因都没查；low / retreat 没对照视频；这次训练的出生点（离障碍 1.2–5.2 m）和评测的 0.5 m 不同（59cb1d6 之后才改）。

#### KLT-SCAN-G1：规划器命令偏多少时 S1 的回答开始不可靠（2026-12-17 01:19–01:29，5090D-17 GPU1 / GPU2）
- 代码：9b64955 + 当时未提交的诊断改动（提交为 488065e，主仓库 `~/InstinctMJ`）；数据：sets/g1_main/v10（96 段）；checkpoint：S1 m36000（`S1_FINAL`），A·def / C·anc 的 S2 m10000；开关：脚本清掉全部 `ACP_*`，probe 带 `ACP_KL_TEACHER` = S1 m36000、`ACP_KL_CLIP_W=exp/KLT-SCAN-G1/teacher_clip_w.tsv`。脚本 `/data/miku/scratch/20261217_s1_cmd_dev/run.sh`：`kl_probe.py <S2 m10000> --eta-obs 1 --num-envs 1024 --collect 400 --batches 8`；`eval_tracker_targets.py <扰动> <S1 m36000> --task Instinct-ACP-Track-RP1-v1 --mode paper --num-envs 1024 --contact-source reference --episodes 8`；结果 (3) 用 340f423 + `eval_tracker_teacher.py`，脚本 `run_teacher.sh`。
- 验证什么：老师锚 (b) 用规划器命令问 S1。(1) S1 自己闭环执行时，接触目标偏多少开始掉成功率；(2) S2 m10000 的规划器命令实际离同一状态的参考命令多远。
- 结果 (1)，S1 m36000 闭环，每种扰动 96 段 × 8 回合（括号里是段数；总体是按段平均，gaps + stepping_stones 占 78 %）。成功和存活几乎相等，掉的成功率都是摔倒，不是终点偏了：

| 扰动 | 总体 | walking (2) | stairs (4) | gaps (39) | stones (36) | beam (3) | climbing (5) | ladder (4) | recovery (3) | 摔倒 |
|---|---|---|---|---|---|---|---|---|---|---|
| noise:0（无扰动） | 0.87 | 1.00 | 0.97 | 0.97 | 0.75 | 0.67 | 0.82 | 1.00 | 1.00 | 0.11 |
| noise:0.1（训练时的噪声） | 0.87 | 1.00 | 1.00 | 0.96 | 0.77 | 0.67 | 0.78 | 0.97 | 1.00 | 0.10 |
| noise:0.2 | 0.88 | 1.00 | 1.00 | 0.95 | 0.78 | 0.67 | 0.88 | 0.94 | 1.00 | 0.10 |
| noise:0.3 | 0.89 | 1.00 | 0.97 | 0.97 | 0.81 | 0.62 | 0.75 | 0.97 | 1.00 | 0.09 |
| noise:0.5 | 0.85 | 1.00 | 0.94 | 0.93 | 0.80 | 0.62 | 0.50 | 0.97 | 1.00 | 0.11 |
| bias:0.1 | 0.88 | 0.94 | 0.94 | 0.97 | 0.77 | 0.58 | 0.78 | 1.00 | 1.00 | 0.10 |
| bias:0.2 | 0.81 | 0.75 | 1.00 | 0.91 | 0.68 | 0.38 | 0.80 | 0.97 | 1.00 | 0.16 |
| bias:0.3 | 0.64 | 0.69 | 0.94 | 0.88 | 0.35 | 0.21 | 0.50 | 0.94 | 0.92 | 0.30 |
| bias:0.5 | 0.45 | 0.56 | 0.88 | 0.76 | 0.12 | 0.04 | 0.15 | 0.62 | 0.38 | 0.46 |
| hands_none | 0.83 | 1.00 | 0.97 | 0.96 | 0.76 | 0.67 | 0.30 | 0.59 | 1.00 | 0.12 |
| feet_none | 0.51 | 1.00 | 0.19 | 0.72 | 0.35 | 0.00 | 0.07 | 1.00 | 0.29 | 0.40 |
| none | 0.46 | 1.00 | 0.28 | 0.71 | 0.36 | 0.00 | 0.00 | 0.06 | 0.12 | 0.39 |

- 结果 (2)，kl_probe，各 131072 行（观测规划器命令的参考行）。T_cmd / T_noise 是 C·anc 每桶中位数之比，A·def 的 T_cmd 基本相同：

| 规划器命令相对参考命令 | C·anc 占比 | A·def 占比 | T_cmd / T_noise |
|---|---|---|---|
| 同一组身体，最大偏差 < 0.05 m | 1.0 % | 0.9 % | 0.14 |
| 0.05–0.10 m | 10.6 % | 10.1 % | 0.55 |
| 0.10–0.15 m | 12.1 % | 12.1 % | 1.3 |
| 0.15–0.20 m | 8.3 % | 8.5 % | 2.5 |
| 0.20–0.30 m | 18.4 % | 15.9 % | 4.6 |
| 0.30–0.50 m | 14.7 % | 14.4 % | 9.6 |
| > 0.50 m | 10.1 % | 12.1 % | 27 |
| 规划器少给身体 | 3.7 % | 5.6 % | 16 |
| 规划器多给身体 | 18.7 % | 17.3 % | 20 |
| 又少给又多给 | 2.4 % | 2.8 % | 27 |
| 两边都没有目标 | 0.2 % | 0.3 % | — |

  - 两边都给的目标的距离（中位数 / p90）：脚 C·anc 0.13 / 0.42 m、A·def 0.14 / 0.48 m；手 0.18 / 0.36 m、0.20 / 0.46 m。
  - 手目标被规划器丢掉的比例：梯子 1 %（A·def 2 %）、climbing 11 %（13 %）、ground_recovery 13 %（19 %）。梯子上参考没给手目标的条目里规划器给了的占 47 %（39 %）。
  - 同一桶内 D_ref 和 D_plan 几乎相等（差 < 0.01，只有“又少给又多给”一桶 C·anc 是 0.26 / 0.31）。
- 结果 (3)，S1 m36000 直接执行 S2 m10000 规划器的命令（01:41–01:46，GPU1，`eval_tracker_teacher.py`，Stage2 任务，paper，96 段 × 16 回合；学生两行取自已有的 `eval/s2{C,A}_m10000/clips/tracker_planner.json`，按数据集重新分组；climbing 的 5 段里有 2 段是 forward_walk）：

| | 总体 | walking (2) | stairs (4) | gaps (39) | stones (36) | beam (3) | climbing (5) | ladder (4) | recovery (3) |
|---|---|---|---|---|---|---|---|---|---|
| S1 + 参考命令（对照） | 0.87 | 1.00 | 0.98 | 0.97 | 0.74 | 0.65 | 0.84 | 0.98 | 1.00 |
| S1 + C·anc 规划器的命令 | 0.72 | 0.19 | 0.97 | 0.84 | 0.72 | 0.52 | 0.17 | 0.97 | 0.00 |
| S1 + A·def 规划器的命令 | 0.75 | 0.38 | 0.95 | 0.84 | 0.79 | 0.48 | 0.26 | 0.98 | 0.00 |
| C·anc 学生 + 自己的规划器 | 0.77 | 0.97 | 0.98 | 0.98 | 0.52 | 0.75 | 0.40 | 0.92 | 0.94 |
| A·def 学生 + 自己的规划器 | 0.62 | 0.31 | 0.94 | 0.82 | 0.45 | 0.54 | 0.26 | 0.97 | 0.00 |

  - S1 用参考命令能做的 82 段（success ≥ 0.75）里，换成规划器命令后保住 59 段（C·anc）/ 61 段（A·def），掉到 ≤ 0.25 的 15 / 10 段。
  - 掉的方式（S1 + C·anc 规划器，对照在括号里）：摔倒 0.13（0.11），离参考超过 1 m 被终止 0.09（0.01），终点偏 0.05（0.00）。多出来的失败主要是离开参考轨迹，不是摔倒。
  - 逐段：lafan1 行走和两段 forward_walk 在进度 17–43 % 处离参考 1 m 被终止；3 段起身都在进度 88 % 处失败（两个规划器都是 0）；climb_76 从 0.94 掉到 0.12 / 0.44。梅花桩 36 段里好 0.25 以上的 7–8 段、差 0.25 以上的 6–7 段，总体持平；gap 39 段里差的 9–10 段。
- 结论 / 后续：
  - 结果 (3) 修正了按偏差距离得出的判断：S1 拿到规划器命令后总体 0.72 / 0.75，相当于持续偏 0.2–0.3 m 的水平，不是“2/3 的命令都答不好”。(b) 的前提按技能分成两类。楼梯、梯子、梅花桩、大部分 gap 上，S1 对规划器命令的回答和对参考命令一样好，梅花桩上还明显好过两个学生（0.72 / 0.79 对 0.52 / 0.45），这些地方 (b) 锚的方向是对的。平地行走、起身、箱子攀爬上，S1 对规划器命令的回答是失败的（0–0.38），而 C·anc 的学生在行走和起身上是 0.97 / 0.94，这些地方 (b) 把学生往失败的回答上拉。
  - 所以 (b) 不该对所有 clip 一视同仁。`ACP_KL_CLIP_W` 现在按“老师用参考命令做不做得到”给权重；(b) 的权重应当按“老师用规划器命令做不做得到”给，这次的 JSON 可以直接算这张表。没有实现。
  - 每步独立的噪声到 ±0.3 m 都不影响 S1；要紧的是持续的偏差。持续偏 0.1 m 没有影响（0.88 对 0.87），0.2 m 开始掉（总体 −6 点，先掉的是 beam、stones、gaps），0.3 m 时精确落脚的技能已经不可靠（stones 0.35、beam 0.21、climbing 0.50），0.5 m 和不给目标一样（0.45 对 0.46）；stones 和 walking 在大偏差下比不给目标还差。楼梯、梯子到 0.3 m 基本不受影响。
  - 开环的 T_cmd 给出同一个分界：0.10 m 以内老师动作的变化小于它训练时噪声造成的变化，0.10–0.15 m 起超过，0.20 m 以上是 4.6 倍以上。
  - S2 m10000 的规划器命令只有约 12 % 的行落在 0.10 m 以内、约 32 % 在 0.20 m 以内；约 43 % 是同一组身体但偏 0.20 m 以上，约 25 % 给的身体不同（多数是多给）。按这个口径，(b) 问到的大多是 S1 训练范围以外的命令。
  - 梯子上“规划器整段不给手目标”的说法不成立：手目标只丢 1–2 %，更多的是多给和位置偏 0.2 m 左右。丢手目标的后果在 climbing 上最重（hands_none 0.30）。
  - 局限：probe 的距离是相对同一状态的参考目标，规划器选了另一个可行的落点（另一个桩、另一步）也算大偏差，所以 43 % + 25 % 是“不可靠”占比的上限；bias 是所有身体同方向、整回合不变，规划器偏差在时间上是否一致没有量；walking / beam / stairs / ladder / climbing / recovery 只有 2–5 段（16–40 回合），单项数字的分辨率是 0.03–0.06；单次运行，paper 模式。
  - 结果 (3) 的局限：闭环里 S1 走到的是它自己的状态，(b) 是在学生走到的状态上问老师，两者不完全是一回事；规划器是 m10000 的快照。
  - 没做：只开 (a) 的 C′ 组；按规划器命令下的老师成功率给 (b) 定 clip 权重。
- 产物：服务器 `/data/miku/runs/instinctmj/exp/KLT-SCAN-G1/eval/diag_cmd_dev/`（`probe_s2{C,A}_m10000.json`、`s1_sweep/*.json`、`s1_sweep_summary.json`）；日志 `exp/KLT-SCAN-G1/logs/cmd_dev_{smoke,noise,probe_bias}.log`；汇总脚本 `/data/miku/scratch/20261217_s1_cmd_dev/summarize.py`。本地没有拷贝。

#### KLT-SCAN-G1 S3 锚重标定 + climb_over 落地 / 后退统计（2026-12-17，5090D-17 GPU1）
- 代码：921cf4c（主仓库 `~/InstinctMJ`，climb_over 箱高 0.55 → 1.00 m）；数据：sets/g1_main/v10；checkpoint：A·def / C·anc S3 m8000（fed8e97 训练，旧箱高 0.40 → 0.95 m）；开关：`ACP_KL_TEACHER` = S1 m36000、`ACP_KL_CLIP_W=exp/KLT-SCAN-G1/teacher_clip_w.tsv`，C·anc 另带它训练时的 `ACP_LABEL_KEEP=0`。脚本 `/data/miku/work/klt_anchor_s3/klt_s3_probe_retry.sh`：`kl_probe.py --task Instinct-ACP-Stage3-RP1-v1 --num-envs 1024 --collect 400 --batches 8 --eta-obs 1`（A·def 加 `--grad-updates 20`），`eval_goal.py --types '^climb_over$' --episodes 100 --num-envs 1024`（paper）。
- 验证什么：收紧 goal 环境 climb_over 的 δ_b 之前，用新老师、新箱高重新量 D（到 S1 老师的动作距离）和 λ₀；两组在 climb_over 上落地 / 后退的情况。
- 结果（kl_probe）：
  - goal 起点的 D（均值 / 中位数，锚的 δ 比的是均值）：

| 地形 | A·def 均值 | A·def 中位数 | C·anc 均值 | C·anc 中位数 |
|---|---|---|---|---|
| climb_over | 0.50 | 0.29 | 0.88 | 0.53 |
| stairs_up | 0.29 | 0.21 | 0.50 | 0.48 |
| stairs_down | 0.24 | 0.22 | 0.51 | 0.50 |
| gap | 0.23 | 0.19 | 0.51 | 0.49 |
| beam | 0.39 | 0.25 | 0.57 | 0.51 |
| stepping_stones | 0.23 | 0.19 | 0.51 | 0.49 |
| ladder | 1.90 | 0.61 | 1.19 | 0.59 |
| getup | 0.33 | 0.14 | 0.39 | 0.30 |

  - climb_over 的 p90：A·def 1.17、C·anc 1.92（长尾，均值比中位数高得多）。
  - 参考起点：D_ref 均值 A·def 1.03 / C·anc 0.22（中位数 0.31 / 0.15）；梯子 + 攀爬 + 起身三族 D_ref 中位数 1.33 / 0.20。
  - C·anc m8000 存下来的 λ：ref 0.077、plan 0.023，goal 各地形（含 climb_over）都是 0.0023，即下限 λ₀ / 10。
  - λ₀（A·def，20 次更新，锚梯度占 10 %）：|g_return| 1.67、|g D_ref| 5.09、|g D_plan| 3.73 → ref 0.033、plan 0.045（代码默认 0.077 / 0.023）。
- 结果（eval_goal，climb_over，每级 100 回合，paper；low = 骨盆曾低于地面以上 0.45 m）：

| 级别（箱高 m） | A success | A clean | A low | C success | C clean | C low |
|---|---|---|---|---|---|---|
| L0（0.55） | .53 | .28 | .70 | .79 | .72 | .14 |
| L1（0.60） | .86 | .68 | .32 | .56 | .52 | .12 |
| L2（0.65） | .92 | .66 | .34 | .16 | .16 | .06 |
| L3（0.70） | .63 | .40 | .55 | .04 | .03 | .03 |
| L4（0.75） | .65 | .38 | .61 | .00 | .00 | .09 |
| L5（0.80） | .32 | .22 | .78 | .00 | .00 | .54 |
| L6（0.85） | .03 | .02 | .98 | .01 | .00 | .12 |
| L7（0.90） | .00 | .00 | 1.00 | .00 | .00 | .00 |
| L8（0.95） | .00 | .00 | .97 | .00 | .00 | .00 |
| L9（1.00） | .00 | .00 | .72 | .00 | .00 | .00 |
| 平均 | .394 | .264 | — | .156 | .143 | — |

  - success_low（成功但落过地）A·def .130 / C·anc .013；success_retreat .004 / .002；fall（终止）.009 / .001。每级有过后退的回合最多 .12（A·def L0），其余 ≤ .05。
- 结论 / 后续：
  - 参考起点上锚有效（C·anc 的 D_ref 是 A·def 的约 1/5）。goal 起点上锚没有起作用：C·anc 的 λ 全在下限。kl_probe 里 C·anc 在 goal 起点上比 A·def 离老师更远（中位数约 0.5 对 0.2–0.3），但训练日志第 7970–8000 次（旧箱高、训练时的课程等级分布）climb_over 的 D 是 A·def 0.74–0.80、C·anc 0.59–0.67，顺序相反，其它地形两组接近。两种量法为什么不一致没查，所以 probe 的这个顺序不能当作 C·anc 离老师更远的证据。两组除老师锚外还差规划器锚和 `track_contact_label` 权重（0 / 5）。
  - climb_over 的均值 D（0.50 / 0.88）都没超过现在 δ 0.97 的加力线 1.45。δ 改成 0.30（加力线 0.45）时两组都在线上，λ 会从一开始就往上调。
  - 训练时 climb_over 的课程只到矮箱子：`terrain_level/climb_over` 第 8000 次 A·def 2.58 / C·anc 2.26，`terrain_max_level/climb_over` 全程最高 2.97 / 2.95，按旧箱高约 0.54–0.58 m。所以上表只有 L0（0.55 m）在训练见过的高度范围内，L1 以上都是外推。L0 上 C·anc 更好也更干净（success .79 / clean .72 / low .14，A·def .53 / .28 / .70）；A·def 在 L1–L5 成功率更高，说明它对没见过的箱高外推得更好，不代表训练到这些高度之后的能力。成功且落过地 A·def .130 / C·anc .013，后退两组都很少。
  - 没解释的地方：A·def 在最矮的 L0 反而比 L1 / L2 差（.53 对 .86 / .92，low .70）。
  - **没做**：对照视频核对 low / retreat 标记的回合（0.45 m 的阈值会不会把深蹲也算进去没有确认）；老师（S1 + 规划器）在新箱高各级的成功率；新箱高上的训练。两个 checkpoint 都是旧箱高训练的，这里的分级成功率不代表新课程的训练结果。
- 产物：服务器 `runs/instinctmj/exp/KLT-SCAN-G1/eval/anchor_s3_newclimb/`（`probe_{Adef,Canc}_m8000.{json,log}`、`retry_{Adef,Canc}_m8000.{json,log}`），日志 `exp/KLT-SCAN-G1/logs/anchor_s3_probe_retry.log`

#### KLT-SCAN-G1：scan 模型 S1 从头训练 + 老师锚对照 A·def / C·anc（2026-12-16 01:08 起，5090D-17 GPU4）
- 代码：S1 b21b823（worktree `/data/miku/work/InstinctMJ-KLT-SCAN-G1-S1`，脚本 `/data/miku/work/klt_scan_g1_s1.sh`、判定 `klt_scan_g1_s1_rule.py`）；数据：sets/g1_main/v10；开关：全部代码默认（scan 池化 / 噪声 / 遮挡、不对称标签 4,1 / 3,1、DC 电机），只显式写 `ACP_DATASET`；迭代：S1 40000（停止规则不过就续到 50000），S2 A / C 各 10000，S3 A·def / C·anc 各 8000。计划和时间表见 `docs/plans/klt_scan_g1.md`。
- 验证什么：在现在的默认配置（scan + 不对称标签 + v10）上，S2 / S3 用 η → 1 + S1 老师锚 + 规划器锚（C·anc）能不能替代 EO75（A·def）：S3 最终效果不差，同时保住 S1 的接触跟踪（梯子 / 攀爬 / 起身的手接触）。老师从旧线 S2EXP-G1 S1 m50000（无 scan、无 DC 电机）换成这次的 S1，clip 权重、δ、λ₀ 跟着重做。
- S1 停止规则：训到 40000 后评 m30000 … m40000（eval_tracker，paper，v10 全部 96 clip，每 clip 8 回合，按 metadata `dataset` 分族），梯子 ≥ 0.7 且攀爬 ≥ 0.6 连续两点成立取第二点为 S1_FINAL；不成立续训到 50000 再评。之后同卡跑老师评测（16 回合）→ 新 `teacher_clip_w.tsv`，再采集 + 预训练规划器。
- 进度：12-16 01:03 第一次启动在 GPU1；S1 进程占满 31.5 GB，放不下原计划的同卡边训边评，停掉改成训完再评。被 SIGKILL 的进程让 GPU1 停在 100 % 利用率、无进程（stuck），12-16 跑一个 1 秒的 torch 小任务后恢复。01:08 在 GPU4 重启，启动日志确认 scan 三项开、`label_neg [4,1]` / `body_w [3,1]`、v10、bins 先验各族占比和 v9 相同（stepping_stones 16.2 %）。
- 12-16 02:08 串联脚本上线（用户要求实验自动接下去）：`/data/miku/work/klt_scan_g1_chain.sh`（只用 CPU，pid 在 `runs/launch/klt_scan_chain.pid`）等 S1 流水线 ALL_DONE，然后 A 线接 S1 的卡、C 线挑另一张空卡（按 launch.sh 同样的规则：clean / ghost、CPU < 80 %、本组最多 2 张卡；没卡每 10 分钟重试，最多 24 h），两条线各跑 `/data/miku/work/klt_scan_g1_line.sh A|C`：S2 10000 → S2 评测（阶段 0 跟踪参考 / 规划器、手接触、gait；A 线另跑 S1 手接触基线和新老师的 kl_probe 标定，只记录）→ S3 8000 → S3 m4000 / m8000 评测（串联赛道、eval_goal L0–3、阶段 0 跟踪、gait、foot_precision）。代码固定在 worktree `InstinctMJ-KLT-SCAN-G1-S23` @fed8e97。冒烟（SCAN-G1 S1 m30000 + 它的预训练规划器、v9，S2 / S3 各 30 次，评测缩小）：A、C 两条线都 ALL_DONE，所有评测都有产物；产物在 `runs/instinctmj/debug/20261216_klt_chain_smoke/`。日志：`exp/KLT-SCAN-G1/logs/pipeline/{s1,chain,A,C}.log`。
- 进度（12-16）：S1 停止规则通过，S1_FINAL = m36000（10:04）。10:43 起 S2 A（GPU4）/ C（GPU0）各 10000 次，14:02 / 14:04 跑完，代码 fed8e97，S1 m36000 起训，预训练规划器 `pretrain/planner_s36.pt`，规划器从 S2 第 7000 次起每 300 次 burst 200 步；C 的 S1 老师锚开（`ACP_KL_TEACHER` + `ACP_KL_CLIP_W`，δ 0.20 取标定值），A 不加。S2 评测后 14:09 / 14:10 链路自动接 S3（Canc / Adef，各 8000 次）。
- S2 m10000 评测（eval_tracker，paper，v10 全部 96 clip × 16 回合；S1 m36000 是老师评测，同样 16 回合）：

| 技能（clip 数，按 clip 名前缀粗分） | S1 ref | A ref | C ref | A plan | C plan |
|---|---|---|---|---|---|
| 总体 | .87 | .77 | .76 | .62 | .77 |
| gap（39） | .96 | .99 | .98 | .82 | .98 |
| posts / stones（28） | .69 | .37 | .41 | .42 | .46 |
| climb（7） | .88 | .68 | .80 | .72 | .85 |
| beam（3） | .62 | .50 | .77 | .54 | .75 |
| ladder（4） | 1.00 | 1.00 | .91 | .97 | .92 |
| exact / stakes（4） | .97 | .89 | .59 | .09 | .45 |
| forward_walk（2） | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |

  - ref = 参考接触目标，plan = 规划器给目标。**plan 下 C 总体 .77 对 A .62**，ground_recovery A 0.00 / C .94、lafan1 A .31 / C .97，A 的规划器目标明显更差；ref 下两组几乎一样（.77 / .76）。两组都比 S1（.87）低，posts 掉得最多（.69 → .37 / .41）。
  - **C 的 forward_walk 两个 clip 全 0**（A 1.00），ref / plan 都是，C 的 exact 也从 .97 降到 .59。待查：是锚把策略拉住导致平地行走 clip 失败，还是 η → 1 造成的。
  - hand（arms，wrist 召回 any / near，S1 m36000 → A → C）：climb .98 / .83 → .85 / .48 → .97 / .65；ladder .89 / .83 → .88 / .67 → .75 / .48；recovery .94 / .89 → .78 / .44 → .85 / .48。A 的 climb 片段数从 251 掉到 122；C 的 climb extra_contact 0.376（A 0.074、S1 0.031）。
  - gait（gap L0 / climb_over L0）：A v_fwd .35 / .37、steps/m 12.3 / 10.0（碎步）、slide .11 / .13；C v_fwd .66 / .63、steps/m 4.1 / 4.7、slide .04 / .05。C 的步态明显更正常（沿用 S1 的步态，没有碎步）。
  - 训练内指标（第 10000 次）：D_ref A 0.80（λ 0，只记录）/ C 0.21（λ 0.54）；term .49 / .39；梯子 term .59 / .41；imag_r 5.71 / 4.92。
  - 小结：锚确实把 C 拉在 S1 附近（D 0.21 对 0.80），步态保住，plan 下总体更好；手接触（ladder recall）C 反而更低，ladder ref .91 / hand near .48，没有保住的证据。S2 单点评测，一个种子，差距要等 S3 再看。
- 结果：S3 待补。
- 产物：服务器 `runs/instinctmj/exp/KLT-SCAN-G1/`（`eval/s2{A,C}_m10000/`、`eval/s1_m36000/`）

#### KLT-G1 第 1 步：标定 δ、λ₀ 和 S1 的 goal 检查（2026-12-15，5090D-17 GPU0 / GPU1）
- 代码：7fd0c0d（主仓库 `~/InstinctMJ`）；数据：sets/g1_main/v9；开关：`ACP_KL_TEACHER` = S2EXP-G1 S1 m50000，`ACP_KL_CLIP_W=exp/KLT-G1/teacher_clip_w.tsv`，`ACP_SCAN_POOL/NOISE/OCCLUSION=off`、`ACP_LABEL_KEEP=0`；`kl_probe.py --num-envs 1024 --collect 400 --batches 8 --eta-obs 1`。
- 验证什么：按计划第 7 节第 1 步，用已有 checkpoint 相对 S1 的 D 定 δ_a、λ₀，并检查 S1 在 S3 goal 环境能不能当老师。
- 结果：
  - 手接触族（梯子 + 攀爬 + 起身）D(o_ref) 中位数：EO75 S2 m10000 0.407，S2 frozen m6000 0.406，EO75 S3 m10000（参考环境）0.523。S1 对自己 0。
  - **δ_a = 0.5 × 0.407 ≈ 0.20**，相当于每个关节动作差的均方根 0.45（策略输出单位），乘 action scale 0.25 ≈ 0.11 rad（约 6.4°）。
  - λ₀（锚梯度占 10 %）：S2（EO75 S2 m10000）|g_J| 14.1、|g_D(o_ref)| 2.09、|g_D(o_plan)| 2.00 → (a) 0.67、(b) 0.70。S3（EO75 S3 m10000）|g_J| 只有 1.68、|g_D(o_plan)| 7.22 → (a) 0.077、(b) 0.023，和 S2 差一个量级，S3 要单独定 λ₀。
  - S3 goal 环境的 D(o_plan) 中位数（EO75 S3 m10000）：stairs_up 0.92、stairs_down 1.05、gap 0.97、beam 1.02、stepping_stones 1.01、climb_over 0.97、ladder 1.81、getup 5.87，是参考环境的 4–5 倍（getup 约 30 倍）。
  - goal 检查（L0，eval_goal 每地形 64 回合）：S1 actor + EO75 S2 规划器 0.221，EO75 S2 自己 0.473；S1 在 beam 0、stepping_stones 0、climb_over 0.06、stairs_up 0.34。
- 结论 / 后续：S2 和 S3 参考环境按计划用 δ_a = 0.20。S3 goal 环境如果按计划取 δ_b = δ_a（gap / stones / beam 取 4·δ_a），等于把一个能过这些地形的策略拉回 S1，而 S1 在 L0 上就过不去，getup 更是差得远。goal 命令本身不是分布外（方向向量在两个阶段都饱和到单位长度），差别来自 goal 地形上的状态。goal 环境的 δ_b 怎么取待用户决定，第 2 步 S2 对照不受影响。
- 产物：服务器 `runs/instinctmj/exp/KLT-G1/eval/probe/{s1self,s2frozen_m6000,eo75_s2_m10000_hand,eo75_s3_m10000}.json`、`goal_L0_*.json`，日志 `exp/KLT-G1/logs/klt_probe_*.log`。
#### SCAN-G1 S1 训练时长评测：各技能成功率随迭代（2026-12-15，5090D-17 GPU0 / GPU3）
- 原因：LBLASYM-G1（S1 只训 8000）两组梯子都是 0，SCAN-G1（S1 30000）的 S3 早期梯子到过 .48。要确定 S1 该训多久。
- 做法：eval_tracker（paper 模式，每个片段从 phase 0 跑到结尾，每个片段 8 回合，数据集 sets/g1_main/v9 共 69 个片段）评测 `rp1AcpTrackV1_SCAN-G1` m2000–m30000，每 2000 一个点，加 m4000；按 metadata 的 `dataset` 字段分技能（同训练日志 `sim/terminated_fraction/<技能>` 的分组）。worktree `InstinctMJ-SCAN-G1` @a8fd9d4，脚本 `/data/miku/work/scan_s1_tracker_curve.sh`。
- 结果（成功率；括号里是片段数）：

| 技能 | 2k | 4k | 6k | 8k | 10k | 12k | 14k | 16k | 18k | 20k | 22k | 24k | 26k | 28k | 30k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ladder (4) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | .06 | .12 | .09 | .47 | .38 | .59 | .78 | .72 |
| climbing (5) | .10 | .05 | .05 | .03 | 0 | 0 | .05 | 0 | 0 | .03 | .03 | .03 | 0 | .60 | .65 |
| balance_beams (3) | 0 | 0 | .08 | 0 | .08 | .83 | .62 | .79 | .12 | 1.00 | .42 | .71 | .50 | .67 | .92 |
| stepping_stones (9) | 0 | .12 | .33 | .42 | .47 | .35 | .81 | .35 | .58 | .97 | .38 | .81 | .65 | .65 | .68 |
| stairs (4) | 0 | .16 | .62 | .88 | .97 | .78 | .94 | .94 | .91 | .94 | .97 | .97 | 1.00 | .97 | .91 |
| gaps (39) | .15 | .90 | .99 | 1.00 | .98 | .99 | 1.00 | .95 | 1.00 | .98 | .92 | .97 | .96 | .97 | .97 |
| walking (2) | .50 | .50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ground_recovery (3) | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 全部 (69) | .11 | .59 | .72 | .74 | .75 | .76 | .83 | .75 | .78 | .86 | .75 | .84 | .82 | .88 | .89 |

- 训练日志对照：LBLASYM 两组到 8k 的 `sim/terminated_fraction/<技能>` 和 SCAN-G1 几乎重合（梯子 0.87–0.90 vs 0.90）。S2EXP-G1 的 S1（训到 50k）：梯子失败比例 16k 前约 0.90，18k–22k 降到 0.58，之后基本平（50k 0.53）；攀爬一直在降（20k 0.53 → 50k 0.31）。
- 结论：
  - 技能学会的先后：getup ≈ 4k，平地 / gap ≈ 6–8k，楼梯 ≈ 8–10k，平衡木 ≈ 12k，梅花桩 ≈ 14–20k，梯子 ≈ 22–28k，攀爬 ≈ 28k（26k 还是 0，28k 一下到 .60）。8000 次时梯子、攀爬、平衡木都是 0。
  - **S1 至少训 30000，推荐 40000**；30k 起每 2k 跑一次 eval_tracker，连续两个 checkpoint 梯子 ≥ .7、攀爬 ≥ .6 就可以停，平衡木 / 梅花桩看连续三个点的平均（片段少，单点能差 0.5 以上），最多 50k。v10 多了 96 条梅花桩片段，梯子在采样里占比更小，可能要更久。
- 产物：服务器 `runs/instinctmj/exp/SCAN-G1/eval/s1_tracker/m*.json`。

#### LBLASYM-G1：不对称接触标签项从 S1 起 + 对照（2026-12-14，5090D-17 GPU0 / GPU1）
- 代码：3138cdb（worktree `/data/miku/work/InstinctMJ-LBLASYM-G1`，脚本 `/data/miku/work/lblasym_g1.sh lbl|ctrl`）；数据：sets/g1_main/v10；开关：lbl 组 `ACP_LABEL_NEG=4,1 ACP_LABEL_BODY_W=3,1`，ctrl 组不设；迭代：S1 从头 8000 / S2 10000 / S3 6000（用户定）
- 流程：S1 → 用本组 S1 m8000 重新 collect（command 标签）+ 预训练 planner（`exp/LBLASYM-G1/pretrain/<arm>/`）→ S2（planner 冻结到 7000，之后 S2-B burst + 25 % 本组预训练 replay）→ S3-c（planner 从 2000 更新）；之后 gait_diag / evaluate_all / eval_goal L0–3 自动跑。冒烟（`runs/instinctmj/debug/20261214_lblasym_smoke/`）S1 / collect / 预训练 / S2 burst / S3 都通过。
- 验证什么：不对称标签能不能让平地抬脚（gait_diag 抬脚高度、每米步数）并且不伤各地形成功率；对照 ctrl 同流程同数据。
- 结果（12-14 22:30 两组都跑完）：
  - 分地形 eval_goal L0–3（每地形 64 回合）：lbl m3000 .566 / m6000 **.705**；ctrl m3000 .424 / m6000 .564。m6000 分地形 lbl / ctrl：stairs_up .90 / .65，stairs_down 1.00 / .98，gap 1.00 / 1.00，beam **.58 / 0**，stones **.19 / 0**，climb_over .97 / .87，getup 1.00 / 1.00，ladder 0 / 0。
  - 赛道 evaluate_all（L0，64 次，摔倒 / 超时就重置）：lbl m6000 前 6 段 ≥ 63/64，stones 33/64，ladder 0/64；ctrl m6000 beam 0/64、stones 0/64、ladder 0/64。全程两组都是 0（卡在梯子）。
  - gait_diag（gap / climb_over L0 的平地段）：S2 m10000 lbl 每米 3.4 步、planner 步长 .56–.66，ctrl 每米 12.5 步、步长 .35；S3 m6000 lbl 8.8 vs ctrl 9.4 步/米，差别基本没了。摆动脚抬高中位数两组都只有约 1 cm（swing_h50 .010–.013 m）。
  - S3 前段梯子补测（12-15，eval_goal paper L0–2，每级 100 回合，`eval/ladder_curve/`）：lbl m500–2500 为 0 / .077 / .003 / 0 / 0；ctrl 全是 0。对照 SCAN-G1 S3-c m1000 .19、m2000 .477。
- 结论 / 后续：
  - 不对称标签明显提高了地形成功率（beam 0 → .58、stones 0 → .19、stairs_up .65 → .90），但没解决抬脚（平地抬脚约 1 cm，和 ctrl 一样）。只跑了 seed 1。
  - 梯子两组都是 0，原因是 S1 只训了 8000：S1 8k 时梯子跟踪完全没学会（训练日志梯子失败比例 lbl .87 / ctrl .90，和 SCAN-G1 8k 的 .90 一样；SCAN-G1 S1 的离线评测梯子到 22k 才起来，见上一节「SCAN-G1 S1 训练时长评测」）。S2 里梯子参考跟踪失败比例一直在 .81–.86（SCAN-G1 S2 .63–.66），S3 前段也从没爬上去过，不是后来丢的。
  - 后续：S1 至少训 30000（推荐 40000，按 eval_tracker 停）后再比较不对称标签。
- 产物：服务器 `runs/instinctmj/exp/LBLASYM-G1/`
#### SCAN-G1：扫描模型（max 池化 + 结构噪声 + 遮挡洞）从 S1 起的三阶段（12-12 20:46 起，5090D-17 GPU1）
- 原因：用户 12-12 要求在扫描模型默认打开（589c90f）的代码上从 S1 重新训练到 S3，其余设置用默认值（EO75：`ACP_PLANB`、`ACP_LABEL_KEEP`、S2 `eta_obs_max` 0.75、三个阶段都有 DC 电机，S3 bursts / bins / 20 s / 地形自适应）。
- 用户定的设置：S1 30000；S2 前先在新扫描下采集并预训练 planner（`pretrain_planner.py collect --labels command` + `train --tag s30`）；S2 从第 0 轮起更新 planner（代码默认，和 EO75-G1 的冻结 planner 不同）；S2 / S3 各 10000。
- 和 EO75-G1 的差别：扫描模型；S1 有 DC 电机（EO75-G1 的 S1 来自 S2EXP-G1 @5b9298f，没有）；S2 planner 不冻结；S1 30000（EO75 是 50000）。
- 第一次启动（@589c90f，20:10）S1 第 500 次迭代 OOM：池化时想象里每条子射线单独投射，(B, K × 9) 的中间张量留在 compile 后的 CUDA graph pool 里；三个开关全关时 4096 env 不 OOM。修复 `a8fd9d4`（投射、retry、取最高点合进一个 custom op，分块投射；parity 与 f81015d 相同）。S1 速度 1.3 it/s（全关 1.9 it/s）。
- 固定 worktree `/data/miku/work/InstinctMJ-SCAN-G1` @a8fd9d4；脚本 `/data/miku/work/scan_g1.sh`；日志 `runs/instinctmj/pipelines/SCAN-G1/pipeline.log`、`runs/launch/SCAN-G1.log`；实验名 `rp1AcpTrackV1_SCAN-G1` → `rp1AcpStage2V1_SCAN-G1` → `rp1AcpStage3V1_SCAN-G1`；预训练输出 `runs/instinctmj/eval/scan_g1_pretrain/`。

#### S2B-G1：S2 后半段周期交替更新 + S3 推迟 planner（12-13 03:04 起，5090D-17 GPU0 / GPU2）
- 原因（用户 12-13）：S2 里 planner 一直冻结，控制器只贴合 `planner_s50`，进 S3 后 planner 一变梯子就掉（交换实验 .59 → .18）。S2 两个退火结束后改成交替更新，让控制器在 S2 里就适应会变的 planner；S3 前 2000 次只更新控制器。
- 代码：9c19bec（worktree `/data/miku/work/InstinctMJ-S2B-G1`，脚本 `/data/miku/work/s2b_s3c_g1.sh`，日志 `runs/launch/S2B-G1.log`、`runs/instinctmj/pipelines/S2B-G1/`）。
- S2-B：`rp1AcpStage2V1_S2B-G1-s{1,2}`，从 EO75 S2 m7000 续训到 10000（eta 0.75 / 1 固定），`planner_update_start_iter 7000`、`planner_burst_period 300`、`planner_burst_steps 200`、`planner_label_source command`、预训练 replay（`eval/s2exp_g1_pretrain/replay_train.pt`）25 %，每 500 存一次，结束时存 replay。两个 seed 并行。
- S3-c：m10000 梯子 L0 成功率高的 seed（平手取 s1）接着跑 `rp1AcpStage3V1_S3C-G1` 5000 次，`planner_update_start_iter 2000`，其余默认（hindsight、burst 5/200/200、梯子摔倒终止开），每 500 存一次，结束时存 replay。
- 评测（`eval/s2b_g1`）：S2-B m7000–10000 梯子 L0；m10000 换外来 planner（S3LADW m1000 的）看敏感性，对照 EO75 m10000；S3-c m0–5000 梯子 L0–L2。对照：EO75 S2 原来的 m8000–10000（.38 / .28 / .56–.67）、S3LADW。
- 结果：待补。

#### SCAN-G1 的 S2 / S3 改成 S2-B + S3-c（12-13 起，5090D-17 GPU1）
- 用户 12-13：SCAN-G1 S1 之后的 S2 / S3 按 S2-B + S3-c 配置，S3 跑 5000。g1_scan_reconstract 合并 acp_origin_reconstruct_g1 @9c19bec（5692d81，只有 HISTORY 冲突）；合并后 S2-B / S3-c 冒烟各 10 iter 通过。
- S1 仍在旧 worktree `InstinctMJ-SCAN-G1` @a8fd9d4 跑完（原 `scan_g1.sh` 外层脚本已停，训练进程保留）；之后的 collect + planner 预训练 + S2 + S3 在 worktree `/data/miku/work/InstinctMJ-SCAN-G1-S2B` @5692d81，脚本 `/data/miku/work/scan_g1_s2b.sh`，日志 `runs/launch/SCAN-G1-S2B.log`。
- S2：`rp1AcpStage2V1_SCAN-G1-S2B` 10000（退火默认；planner 冻结到 7000，之后每 300 次 burst 200 步，command 标签，25 % scan 预训练 replay，每 1000 存）；S3：`rp1AcpStage3V1_SCAN-G1-S3C` 5000（planner 从 2000 开始更新，每 500 存）。结束时存 replay。评测 `eval/scan_g1_s2b`。
- 12-13 用户：S3 预算加到 10000。外层脚本 `scan_g1_s2b.sh` 在 S3-c it≈4420 时停掉（训练进程保留，避免它的评测和续训抢 GPU1）；`/data/miku/work/scan_g1_s3r10k.sh`（worktree `InstinctMJ-SCAN-G1-S3R` @13c9513，日志 `runs/launch/SCAN-G1-S3R.log`）等 5000 结束后从 model_5000 带存档的 planner + 转移 replay 续训到 10000（设置不变），再跑原脚本的评测（S2 m7000–10000 L0，S3 m1000–10000 L0–2，`eval/scan_g1_s2b`）。
- 12-13 用户：SCAN-G1 S3-d：从 S2-B m10000 + S2 的 planner replay（34 万参考样本，command 标签）起 S3，`planner_update_start_iter 3000`，共 8000，其余同 S3-c；转移 replay 和 S3-c 一样由 warmup 收集（S2 存档格式不合）。`rp1AcpStage3V1_SCAN-G1-S3D3K`，worktree `InstinctMJ-SCAN-G1-S3D3K` @13c9513，脚本 `/data/miku/work/scan_g1_s3d3k.sh`，5090D-17 GPU0，评测 `eval/scan_g1_s3d3k`（m1000–8000 梯子 L0–2）。结果：待补。
- 12-14 最终效果评测（`scan_final_eval.sh`，5090D-17 GPU0/1；赛道 evaluate_all 64 次 render-best，难度 = 各地形训练到的最高难度（四舍五入 terrain_max_level）；分地形 eval_goal L0–3 paper 100 回合）。对照组是不带 scan 的同一配方 S3C-G1 m5000：
  - 赛道全程（getup→gap→climb→su→sd→beam→stones→ladder）：SCAN-S3C m3000 15/64、m4000 6/64、m5000 0、m10000 0；S3D3K m4500 11/64、m7283 0；无 scan m5000 0。m10000：gap3 41/64（23 次摔倒）、stairs_up 23/64、beam 0/64、stones L1 0/64、梯子 0/64（50 次超时）。S3D3K m7283 除梯子外全部 ≥ 59/64，梯子 0/64（48 次超时）。
  - 分地形平均成功率：SCAN m3000 .771、m4000 .761、m5000 .567、m10000 .511；S3D3K m7283 .739；无 scan m5000 .749。梯子 L0–2：SCAN m2000 .477（峰值）→ m4000 .03 → m6000 起 0；无 scan S3C m500 .627 → m3000 起 0。
  - 结论：scan 模型让梯子在 S3 早期（planner 冻结 / 刚开始更新时）能爬到更高（SCAN m2000–3000 的梯子和全程通过率都好于其他所有 G1 run），但 planner 开始更新之后几千次迭代内梯子全部退化到 0，和无 scan 的结果一样。S3-c 续训到 10000 只会更差（beam、stones、gap、stairs_up 都退化）；S3D3K（S2 planner replay + planner 从 3000 开始更新）的非梯子地形最稳。最好的 checkpoint 是 SCAN-S3C m3000（全程 15/64，梯子 30 %）和 S3D3K m4500（全程 11/64，梯子 45 %）。结果 `exp/SCAN-G1/eval/s3c_m{5000,10000}`、`exp/SCAN-G1-S3D3K/eval/s3_m7283`、`exp/S2B-G1/eval/s3c_m5000`。
- 结果：待补。

#### S3FOOT-EO75（12-12 起，5090D-17 GPU2）
- 代码：b447488（worktree `/data/miku/work/InstinctMJ-S3FOOT-G1`，脚本 `/data/miku/work/s3foot_eo75.sh`）；开关全用默认（= S3LADW-EO75 + 脚恢复踩偏扣分 + `ACP_S3_FOOT_MISS` + beam / stones 限速 0.8）；从 EO75 S2 m10000 起，S3 10000 iter。
- 验证什么：beam / stepping_stones 的过障速度、落点（`foot_precision`）和成功率，和 S3ADAPT-EO75 / S3LADW-EO75 同期 checkpoint 对比；楼梯 / gap 是否受影响。
- 结果：待补。

#### S3LADW-EO75（12-12 23:4x 起，5090D-17 GPU0）
- 代码：b746ce9（worktree `/data/miku/work/InstinctMJ-S3LADW-G1`，脚本 `/data/miku/work/s3ladw_eo75.sh`）；开关全用默认（梯子子目标课程关、梯子正对 + 加宽）；从 EO75 S2 m10000 起，S3 10000 iter。
- 之前的 S3LGOFF-EO75 用户 12-12 23:2x 要求停掉，停在 it 3481（`model_3481.pt`）。它的梯子 eval（L0/L1/L2）：m1000 24/20/14 %，m2000 0/2/0 %；m1000 成功的样子是冲上去胸口压到平台边、手撑平台、抬膝翻上去，m2000 胸口压在边上抬不了膝（渲染 `eval/s2exp_g1/s3lgoff_ladder_L0`）。
- 验证什么：梯子正对 + 加宽之后，ladder 在 it 1000–2000 之间还会不会塌。
- 结果（12-13，已跑完 10000）：还是塌，梯子 L0 m1000 .25 → m2000 .03 → m3000 / m4000 0，失败全是超时（摔下来躺在梯子底下，见 12-13 改动记录 f412cc1）。

#### S3LGOFF-EO75 + LGOAL A/B（12-12，5090D-17）
- LGOAL A/B（21:24 / 21:28 起，GPU2 / GPU0，worktree `/data/miku/work/InstinctMJ-S3ADAPT-G1` @f5ef24e，脚本 `/data/miku/work/lgoal_ab.sh`）：`rp1AcpStage3V1_LGOAL-{on,off}`，从 EO75 S2 m10000 起 1000 iter、每 250 存，只差 `ACP_S3_LADDER_GOAL`。ladder L0/L1/L2（平台终点、100 eps、20 s）：S2 起点 34/21/3 %；开 m1000 1/1/4 %（m750 已 1/2/0）；关 m1000 22/9/10 %（m250 0/0/0 后回升）。结论：子目标课程开着时 L0 塌掉，改成默认关（e5dd767）。结果 `runs/instinctmj/eval/s2exp_g1/lgoal_ab`。
- S3ADAPT-EO75 用户 12-12 21:28 要求提前结束，停在 it 8171（`model_8171.pt`，最后一个整千 m8000），给 A/B 腾卡。
- `rp1AcpStage3V1_S3LGOFF-EO75`（22:10 起，GPU0，worktree `/data/miku/work/InstinctMJ-S3LGOFF-G1` @e5dd767，脚本 `/data/miku/work/s3lgoff_eo75.sh`）：= S3ADAPT-EO75 + 梯子子目标课程关（新默认），从 EO75 S2 m10000 起 10000 iter，开关全用默认。
- 验证什么：关掉课程后 ladder 能否在整个 S3 里保持 / 提升，其他地形是否受影响（和 S3ADAPT-EO75 的同期 checkpoint 对比）。
- 结果：待补。

#### S3ARM：binscw / EO75 的 S3 加手臂接触改动的对比（12-12 14:08 起，5090D-17 GPU0 / GPU1）
- 原因：12-12 测量（scratch `20261212_arm_target_use`，结果 `eval/s2exp_g1/arm_target_use_m10000`）：binscw 和 EO75 的 S3 m10000 都不执行 planner 的手目标，去掉手肘目标（arms_none）成功率不降（binscw 0.554 vs 0.506，EO75 0.347 vs 0.349）；binscw 手目标出现时 52–96 % 离手 > 0.5 m，在目标附近接触 0–3 %（梯子 13 %）。S2 frozen m6000 还能在参考位置 0.15 m 内做出 56–81 % 的参考手接触（S1 72–94 %，`eval/s2exp_g1/arm_contact_s1s2`），手是在 S3 丢的。原因之一：label 项是 c_meas × (±1)，不碰不扣分、碰错扣 1；距离项 σ 0.2 / 截断 0.5 m，远处没有梯度。
- 代码：`2c033c5`（三个开关，默认关）：`ACP_S3_LABEL_NONEG=1` 碰错位置 0 分；`ACP_S3_MISS=5` 新项 `commanded_contact_miss`，手 / 肘的目标消失（超过 frozen memory）而期间没碰到任何东西，扣 5（乘 dt 后）；`ACP_S3_ARM_CMD=3,0.5,1.0` 手肘 body 权重 3、σ 0.5、截断 1.0。原定的“目标跳 > 0.25 m 也算结束”在冒烟里因 planner 解码在扫描点间跳变，错过次数虚高约 100 倍（想象里每步 −31 vs −0.2），改为默认关（第二个参数可开）。
- 固定 worktree `/data/miku/work/InstinctMJ-S3ARM-G1` @2c033c5，两条都 10000 次迭代、只训 S3：
  - `rp1AcpStage3V1_S3ARM-binscw`（GPU0，脚本 `/data/miku/work/s3arm_binscw.sh`）：= `-binscw`（S2 frozen m6000 起，planner 冻结）+ 三个开关。对照 `-binscw` m10000。
  - `rp1AcpStage3V1_S3ARM-EO75`（GPU1，脚本 `/data/miku/work/s3arm_eo75.sh`）：= `EO75-G1-burst-dc`（EO75 S2 m10000 起，eta_obs_max 0.75、ACP_LABEL_KEEP、planner bursts）+ 三个开关。对照 EO75 S3 m10000。
- `-binscw` 续训到 20000 的那条按用户要求 12-12 13:4x 停在 model_15456。
- 结果（12-12，各地形 50 回合 × m0..m10000，`eval/s2exp_g1/s3arm_curve/curve.json`，15 s 超时）：总体 binscw-arm .29 → .47（m10k），EO75-arm .27 → .53（m2k 起 .51–.59，最好 m9k .59）。EO75-arm 的 box_ascent / climb_over / getup / gap 好得多；梯子两条都从起点 .06 / .03 掉到 0（m2k 起），beam / stones 一直 ≤ .12。

#### S3ADAPT-EO75：S3 新默认（EO75-arm 设置 + 20 s + 地形自适应分配）（12-12 18:54 起，5090D-17 GPU0）
- 原因：用户 12-12 要求：S3 目标超时 15 → 20 s；目标 env 按地形学习进度自适应分配（卡在 0 级的地形多给 env，保留下限）并默认打开；EO75-arm 的设置设为 S3 默认，开新 run。
- 代码：`676411e`（`ACP_S3_TERRAIN_ADAPT`：reset 时以 q=0.2 按 (1 − 该地形成功率) × (1 + 卡 0 级 ? 1 : 0) 重抽地形，份额限在均分的 0.5–3 倍；每个 env 分地形记住课程状态；checkpoint 存地形和分地形表；recorder 的地形 / tile 改取回合第一步）、`397ea2a`（goal_episode_s 20 s，自适应默认开）、`f5ef24e`（S3 默认：eta_obs_max 0.75、planner bursts 5/200/200/0.5/5、ACP_LABEL_KEEP 开；有 plan-B commanded 项时 `ACP_S3_ARM_CMD=3,0.5,1.0`、`ACP_S3_LABEL_NONEG=1`、`ACP_S3_MISS=5` 默认开，`off` 关）。
- 固定 worktree `/data/miku/work/InstinctMJ-S3ADAPT-G1` @f5ef24e；`rp1AcpStage3V1_S3ADAPT-EO75`，脚本 `/data/miku/work/s3adapt_eo75.sh`，日志 `runs/launch/S3ADAPT-EO75.log`；从 `rp1AcpStage2V1_EO75-G1-frozen` model_10000 起 10000 次迭代，只设 ACP_PLANB=1（同 S2 planner），其他全用默认。对照 S3ARM-EO75（但 S3 训练场现在是 8 类地形、超时 20 s，评测不能直接和 15 s 的曲线比）。
- 12-12 之后（用户：EO75 开过的开关全部改为默认）：`ACP_PLANB` 默认开（`ACP_PLANB=0` 复现非 plan-B 的 run），`ACP_LABEL_KEEP` S2 / S3 默认开，S2 `eta_obs_max` 默认 0.75。这条 run 的 worktree 固定在 f5ef24e，不受影响。
- 结果：待补。

#### EO75H-G1：EO75-G1 的 S3 加手接触准入闸的对照（12-12 排队，5090D-17）
- 原因：用户 12-12 要求把 yzq 的手接触准入闸（`--admit_hand_types` 等）做成开关，打开后和 EO75-G1 的 S3 对照。要打断的循环：不用手也成功的梯子 / 攀爬回合进入 planner 缓冲 → planner 手召回下降（S3 里梯子 1.00 → 0.19）。
- 代码：`b1546a2`（agent 参数 `planner_admit_hand_types / _min / _min_rise / _min_z`，默认关），固定 worktree `/data/miku/work/InstinctMJ-EO75H-G1`。脚本 `/data/miku/work/eo75h_g1.sh`，日志同 EO75-G1（`pipelines/EO75-G1/pipeline.log`）。
- 设置：和 EO75-G1 的 S3 完全相同（从 `rp1AcpStage2V1_EO75-G1-frozen` model_10000 起，10000 次迭代），只多了 `--agent.planner-admit-hand-types ladder,box_ascent,climb_over`：成功的目标回合若双脚爬升 ≥ 0.55 m，需要 ≥ 15 步手或肘接触（高出起点地面 ≥ 0.20 m）才进 planner 缓冲。参数取 yzq 的 v3（15 步、0.55 m、0.20 m）；地形换成 G1 训练场的对应项。TB 新指标 `planner/hand_rejected_episodes`。
- 卡：等 S2 model_10000 出来后，用 5090D-17 上第一张没有任何进程的卡（0–6 号连续两次检查都空）；没有的话等 EO75-G1 的 S3 跑完用 GPU7。
- 结果：待补。

#### EO75-G1：S2 冻结 planner + eta_obs 上限 0.75 + 参考接触标签不退火，S3 同样设置 + planner 交替更新 + 电机曲线 + bins（12-12 排队，5090D-17 GPU7）
- 原因：用户 12-12 决定借鉴 yzq PartyMimic 的 EO75（`--eta_obs_max 0.75 --label_keep`）。S2EXP 的 frozen 臂在 eta_rew≈0.94 时攀爬崩掉：退火掉的参考项没有被冻结 planner 下的 commanded 项接替；S3 里控制器忘掉梯子。
- 代码：`8ac161b`（新增 agent 参数 `eta_obs_max`、环境变量 `ACP_LABEL_KEEP`，都默认关），固定 worktree `/data/miku/work/InstinctMJ-EO75-G1`。脚本 `/data/miku/work/eo75_g1.sh`，日志 `runs/instinctmj/pipelines/EO75-G1/pipeline.log`。
- S2：`rp1AcpStage2V1_EO75-G1-frozen`，和 S2EXP 臂 1 相同（S1 `rp1AcpTrackV1_S2EXP-G1` m50000、`planner_s50.pt`、planner 冻结），加 `--agent.eta-obs-max 0.75`、`ACP_LABEL_KEEP=1`，10000 次迭代。注意：`ACP_DC_MOTOR` 现在默认开，S2 也带电机曲线（S2EXP 臂 1 没有）。
- S3：`rp1AcpStage3V1_EO75-G1-burst-dc`，从上面 S2 的 model_10000 起，10000 次迭代：参考 env 以 0.75 的概率看 planner 目标（目标 env 始终看 planner）、`ACP_LABEL_KEEP=1`、planner 交替更新（同 burst-dc：N=5、gap 200、K=200、new_frac 0.5、E=5），其余用 `8ac161b` 的默认（电机曲线、参考 env 从 reset bins 起步 + 片段权重先验、论文 move2goal、QDX 10,8）。
- 启动方式：等 GPU7 上的 `-binscw` 结束并确认 GPU7 没有别人的进程，先各跑 30 次迭代的冒烟（检查 eta 上限和 label keep 的日志），通过后再跑正式训练。
- 对照：S2 和 S2EXP 臂 1（frozen）比 7000 之后攀爬 / 梯子是否还崩；S3 和 burst-dc、binscw 比。
- 结果：待补。

#### S2EXP-G1-frozen6k-binscw：S3 参考 env 用 reset bins 起步 + 片段权重先验（12-12 00:18 起，5090D-17 GPU7）
- 代码：`89b0233`，固定 worktree `/data/miku/work/InstinctMJ-S3BINSCW-G1`；和下面的 `-bins` 相同，只多了 `return_clip_weights=True`（启动日志：先验 balance_beams 16.0 %、climbing 11.9 %、gaps 9.4 %、ground_recovery 11.9 %、ladder_climbing 15.9 %、stairs 12.5 %、stepping_stones 16.2 %、walking 6.2 %，和 S2 一致）。脚本 `/data/miku/work/s2exp_s3binscw.sh`，日志 `runs/launch/S2EXP-s3binscw.log`，实验名 `rp1AcpStage3V1_S2EXP-G1-frozen6k-binscw`，10000 次迭代。
- 验证什么：同下。
- 结果：待补
- 结论 / 后续：待补
- 产物：服务器 worktree `logs/instinct_rl/rp1AcpStage3V1_S2EXP-G1-frozen6k-binscw/`
- 续训到 20000（用户 12-12：S3 level 2.25 → 3.35 → 4.60 → 5.09，到 m10000 还在涨）：12-12 12:04 起，5090D-17 GPU0（用户同意第 3 张卡，FLEET_CARD_CAP=3）。脚本 `/data/miku/work/s2exp_s3binscw_r20k.sh`，日志 `runs/launch/S2EXP-s3binscw-r20k.log`；同一 worktree、同样开关（planner 冻结），从 m10000 同阶段续训（迭代计数接着 10000 算，reset bins 399/399 恢复），新 run 目录在同一实验名下。

#### S2EXP-G1-frozen6k-bins：S3 参考 env 用 reset bins 起步（12-11 23:49 起，5090D-17 GPU7；12-12 00:17 停在 m1598：先验按 bin 均匀（return_clip_weights=False，gaps 占 44.6 %），改跑上面的 -binscw）
- 代码：`f5ffdac`，固定 worktree `/data/miku/work/InstinctMJ-S3BINS-G1`；和 `-paperdc` 相同（planner 冻结、论文 move2goal、qd_excess 10,8、电机曲线），只多了默认的 `ACP_S3_REF_START=bins`。脚本 `/data/miku/work/s2exp_s3bins.sh`，日志 `runs/launch/S2EXP-s3bins.log`，实验名 `rp1AcpStage3V1_S2EXP-G1-frozen6k-bins`，10000 次迭代，起点 S2EXP-G1 frozen `model_6000.pt`。
- 验证什么：`-paperdc`（参考 env 从 phase 0 起步）里 controller 丢掉了爬梯：梯子参考回合终止 0.90、跑完片段 0.07 → 0，梯子片段的参考跟踪成功率 1.0 → 0（m3000），S3 梯子 7.2 %（m1000）→ 0。看 reset bins 能不能保住梯子跟踪和 S3 梯子成功率，其他地形有没有变差。
- 结果：待补
- 结论 / 后续：待补
- 产物：服务器 worktree `logs/instinct_rl/rp1AcpStage3V1_S2EXP-G1-frozen6k-bins/`

#### S2EXP-G1-frozen6k-paperdc：S3 冻结 planner + 论文 move2goal + qd_excess + 电机曲线（12-11 19:59 起，5090D-17 GPU1）
- 代码：`ca593eb`，固定 worktree `/data/miku/work/InstinctMJ-S3PAPERDC-G1`；和下面的 `-paper` 一样，只多了默认开的 `ACP_DC_MOTOR`（G1 扭矩-速度曲线；S2 起点 m6000 是没有电机曲线训的）。脚本 `/data/miku/work/s2exp_s3paperdc.sh`，日志 `runs/launch/S2EXP-s3paperdc.log`，实验名 `rp1AcpStage3V1_S2EXP-G1-frozen6k-paperdc`，10000 次迭代。
- 验证什么：同下；另外看电机曲线下的平地速度和关节速度。
- 结果：待补
- 结论 / 后续：待补
- 产物：服务器 worktree `logs/instinct_rl/rp1AcpStage3V1_S2EXP-G1-frozen6k-paperdc/`

#### S2EXP-G1-frozen6k-paper：S3 冻结 planner + 论文 move2goal + qd_excess（12-11 19:45 起，5090D-17 GPU1；19:58 停在 m623，用户要求加电机曲线，改跑上面的 -paperdc）
- 代码：`94a03b6`（`acp_origin_reconstruct_g1`），固定 worktree `/data/miku/work/InstinctMJ-S3PAPER-G1`（`logs/` 是 worktree 里的目录，和 S2EXP-G1 一样）；数据：`sets/g1_main/v9`（`MOTION_FOLDER`）；开关：`ACP_PLANB=1`，其余默认（`ACP_S3_QDX` 默认 10,8，move2goal 论文门控），`--agent.planner-update-start-iter 1000000000`（planner 全程冻结）；迭代：S3 10000，起点 S2EXP-G1 frozen 臂 `model_6000.pt`。脚本 `/data/miku/work/s2exp_s3paper.sh`，日志 `runs/launch/S2EXP-s3paper.log`，实验名 `rp1AcpStage3V1_S2EXP-G1-frozen6k-paper`。
- 验证什么：S3 里 planner 照常更新时梯子的手部目标塌掉（爬梯手 recall 1.00 → 0.62（m1000）→ 0.19（m3000）），梯子 6 % → 0；前一条 `frozen6k`（5b9298f，planner 更新、速度线性 move2goal、无 qd_excess）停在 m7782：总体 49.3 %，梯子 0，getup 11 %，climb_over 64 %（`runs/instinctmj/eval/s2exp_g1/s3frozen6k_m7782`，对照 `s3frozen6k_ladder_ab`）。这条看冻结 planner 后梯子能不能保住，以及平地速度。
- 结果：待补
- 结论 / 后续：待补。中间试跑 `frozen6k-pfrz`（5b9298f，只冻结 planner）停在 m383，不用。
- 产物：服务器 worktree `logs/instinct_rl/rp1AcpStage3V1_S2EXP-G1-frozen6k-paper/`

#### ACP-Restruct-G1：G1 训练集 v7 三阶段全量训练（12-09 01:23 起，5090D-17 GPU0）
- 代码：`3ca7ab3`（`acp_origin_reconstruct_g1`），固定 worktree `/data/miku/work/InstinctMJ-ACP-Restruct-G1`（分离 HEAD，`logs -> /data/miku/runs/instinctmj`）；启动脚本设 `PYTHONPATH=<worktree>/src`，确认 import 的是 worktree 代码。
- 数据：`ACP_DATASET=~/Datasets/sets/g1_main/v7`（118 段）。Stage 3：梁宽 0.215 → 0.17 m，梯子 50 度。
- 开关：除 `ACP_DATASET` 外全默认（含 12-08 的新默认 `ACP_PI_SCAN=wide`、`ACP_JOINT_REWARD=per_joint`）；无抓握。
- 启动：`train_pipeline.sh /data/miku/runs/instinctmj/pipelines/ACP-Restruct-G1 --robot RP1 --seed 1`，30000 / 10000 / 10000 次迭代，默认环境数和存盘间隔。启动脚本 `/data/miku/work/start_ACP-Restruct-G1.sh`，日志 `/data/miku/runs/launch/ACP-Restruct-G1.log`，实验名 `rp1AcpTrackV1_` / `rp1AcpStage2V1_` / `rp1AcpStage3V1_ACP-Restruct-G1`。
- 冒烟（同机 GPU1，同一 worktree 和数据，`--iters "1 40 40"`，01:26–01:36）：三个阶段都 exit 0，Stage 2 从 Stage 1 model_1、Stage 3 从 Stage 2 model_40 接上；Stage 2 1.43 it/s，Stage 3 1.15 it/s。冒烟的 run 目录和 pipeline 目录已删。
- 启动后：Stage 1 前 500 次只训世界模型（2.43 it/s，整卡约 27 GB），it 1500 时 1.94 it/s。按 g1_acp_v2_s1 的速度估计共约 9 h。
- 结果：（待补）

#### g1_acp_v2_s1：G1 训练集 v2 三阶段全量训练（12-08 00:12 起，5090D-17 GPU0）
- 代码：`51570ea`（`acp_origin_reconstruct_g1`）。服务器固定 worktree `/data/miku/work/InstinctMJ-g1v2_s1`（分离 HEAD，带 `logs -> /data/miku/runs/InstinctMJ` 软链）。env 的 editable 安装指向 `~/InstinctMJ/src`（默认分支），所以启动脚本设了 `PYTHONPATH=<worktree>/src`，启动前确认过 import 的是 worktree 里的代码。
- 数据：`ACP_DATASET=~/Datasets/sets/g1_main/v2`（= `acp_origin_reconstruct_g1_v2`，295 段，和 `MOTION_FOLDER` 相同，显式设置是为了固定版本）。
- 开关：除 `ACP_DATASET` 外全是默认：`ACP_EVAL_TERMS=1`、`ACP_STAGE1_TERMS=1`、`ACP_EVAL_Z=1`、`ACP_CONTACT_TARGET=surface`、`ACP_CONTACT_DIST` 开（-2.0，1,1,2，0.5 m）、`ACP_PLANNED_CONTACT=surface`（σ 0.2 m）、`ACP_ARM_POSTURE=-2`、`ACP_S3_RETENTION=0.2`、`ACP_S3_LADDER_GOAL` 开、`ACP_S3_PROGRESS=3000`（γ 1）。没有抓握。
- 启动：`train_pipeline.sh /data/miku/runs/InstinctMJ/pipelines/g1_acp_v2_s1 --robot RP1 --seed 1`，30000 / 10000 / 10000 次迭代，4096 / 2048 / 2048 个环境，每 500 次存盘。启动脚本 `/data/miku/work/start_g1_acp_v2_s1.sh`，日志 `/data/miku/runs/launch/g1_acp_v2_s1.log`，实验名 `rp1AcpTrackV1_` / `rp1AcpStage2V1_` / `rp1AcpStage3V1_g1_acp_v2_s1`。
- 验证什么：G1 + v2 数据（含梯子）+ 按 G1 数据重新设计的 Stage 3 训练场，三个阶段能否正常训完；Stage 1 各类别（尤其梯子）的跟踪终止率；Stage 3 各地形能升到几级、梯子能否离开最低级。
- 启动后：Stage 1 前 500 次只训世界模型（2.31 it/s，整卡 28.8 GB）；it 650 起训策略，1.93 it/s，整卡 25.5 GB / 32.6 GB。按这个速度 Stage 1 约 4.3 h。
- 冒烟（同机 GPU1，同一 worktree 和数据，`--iters "1 40 40"`、环境数和正式 run 一样）：检查 Stage 2 / 3 全量环境数下的显存和能否接上。结果（00:24–00:33）：三个阶段都 exit 0，Stage 2 从 Stage 1 的 model_1、Stage 3 从 Stage 2 的 model_40 接上；Stage 2 1.43 it/s、torch 预留 14.3 GB，Stage 3 1.13 it/s、torch 预留 12.8 GB，Stage 3 时整卡约 21 GB（32.6 GB 卡），没有 OOM。v2 的 Stage 3 高度图已有缓存，没有重算。Stage 2 前 40 次 planner 的 occ / acc 是 nan（还没有 planner 样本），Stage 3 正常（acc 0.87）。冒烟的 run 目录和 pipeline 目录已删。按冒烟速度估计正式 run：Stage 1 约 4.3 h、Stage 2 约 1.9 h、Stage 3 约 2.5 h，共约 9 h。
- 结果（12-08 09:46 三个阶段都 exit 0；Stage 1 00:12–04:38、Stage 2 04:38–07:06、Stage 3 07:06–09:46，共 9.5 h）：
  - 训练日志末尾：Stage 1 it 30000 surv 0.83、ep_len 104、term 0.63、梯子 term 0.63（it 2000 时 0.93）；Stage 2 it 10000 surv 0.83、term 0.61、梯子 term 0.73；Stage 3 平均地形等级 1.24（it 1000）→ 4.46（3000）→ 5.06（5000）→ 5.49（9000）→ 5.41（10000，满级 9），后半程基本停住，梯子 term 一直 0.70–0.86。Stage 1 前 500 次 `pi nan`（只训世界模型时策略项未定义，之后正常），扫描报的 Error/NaN 就是这 50 行，没有 Traceback。
  - goal 评测（`eval_goal.py`，Stage 3 `model_10000`，arena seed 0，每格 100 回合，5090D-17 GPU0，worktree 代码，`eval_goal_10000_{paper,robust}_seed0.json` 在 run 目录）：paper 总成功率 56.9 %（fall 33.7 %），robust 51.7 %（fall 38.5 %）。paper 各地形 10 级平均：box_descent 100、gap 99.3、getup 98.7、walkup_platform 96.4、platform 95.6、stairs_down 93.7、uneven_climb 87.8、vault 83.8、box_ascent 82.6、climb_over 69.3、walled_stairs_down 66.8、stairs_up 57.5（L0–5 78–96 %，L6 起 31/20/5/0）、discrete_platforms 16.2、walled_stairs_up 13.9、pallets 12.1、beam 4.1、stepping_stones 2.6、double_stones 1.1、**ladder 0（10 级全 0，fall 0：全部 15 s 超时，不上梯）**。窄落脚点几类失败几乎全是 `goal_fall`（84–99 %）。robust 下 platform 掉到 78.8、walkup_platform 62.6、stairs_up 46.1，其余排序不变。
  - clip 评测（`eval_tracker.py --mode robust --num-envs 1024`，每段 8 回合，295 段，5090D-17 GPU1；JSON 在各自 run 目录 `eval_tracker_<it>_robust.json`）：Stage 1 `model_30000` success 0.269 / survive 0.285 / strict 0.189 / 接触标签一致 0.898；Stage 2 `model_10000` success 0.235 / survive 0.311 / strict 0.157 / 0.853。脚本的 family 分类不认 G1 片段名，全部归到 `stepping`，下面按片段名前缀分（Stage 1 → Stage 2）：gap（32 段）0.96 → 0.92、multiterrain（7）0.93 → 1.00、ground（10）0.72 → 0.35、stairs（6）0.58 → 0.52、bones（7）0.46 → 0.70、DB（26）0.25 → 0.00、BEI（21）0.20 → 0.00、ladder（10）0.20 → 0.04、box（9）0.12 → 0.28、posts（46）0.10 → 0.10、climb（6）0.04 → 0.23、**跑步 run/left/right/forward（79 段）0.02 → 0.01**。success ≈ survive，失败基本是摔倒。评测时报 5–7 % "illegal frames" 的片段大多是这批跑步片段（参考本身有穿模帧）。
  - 渲染（`render_goal.py --mode paper --episodes 2`，14 格，5090D-17 GPU1）：`/data/miku/runs/instinctmj/eval/g1v2_s1_m10000_goal/`，本地 `logs/eval/g1v2_s1_m10000_goal/`。ladder L0 / L3 四个回合都是 `goal_time_out`、没到达。
  - Stage 1 跟踪视频（`replay_episodes.py --mode robust --episodes 2` + `render_replay.py`，用的是 7692159 改好的 G1 版脚本，9 段片段，`model_10000` 和 `model_30000` 各一套）：`/data/miku/runs/instinctmj/eval/g1v2_s1_m{10000,30000}_clips/`，本地 `logs/eval/` 下同名目录。录像用 Stage 1 训练时的终止条件（骨盆高度偏差 0.25 m、水平偏差 0.5 m），比 clip 评测严。结果：gap 两个 checkpoint 都能跑完；posts_bulge 和 DB_00197 从 10000 次时 1–2 s 就停，到 30000 次能跑完；两段梯子在两个 checkpoint 下都在开头 0.4–1.8 s 因骨盆高度偏差被终止（ladder_68 每次都是 0.4 s）；right_45_walk 4 个回合都停在 5.3 s，run_forward 停在 2.4–3.3 s。参考动作检查（run_forward_0.9s_step0.5s）：脚最多穿进地面 2.1 cm、身体没有穿模，第 118 / 157 / 227 帧有关节跳变（最大 0.39 rad/帧），说明跑步片段失败不主要是数据穿模。
  - 迈脚 / 撑手诊断（`model_30000`，7 段片段；分析脚本 `/data/miku/scratch/20261208_g1_stage1_render/contact_stats.py`，诊断输出在同一目录 `diag/`）：
    - 逐帧对比：落脚次数和参考相当，但抬脚高度只有参考的 1/4–1/2，参考骨盆升高 0.19–0.29 m 时机器人不升。`run_*` / `right_*` 片段里有上台阶。梯子：ladder_46 参考手接触约 1/3 的时间、机器人 0；本 run 无抓握。
    - `replay_episodes --mode paper --ref-pd`：7 段全部在 0.7–1.4 s 停，包括策略能跑完的 DB_00197，所以这个测试在 G1 上判断不了可行性。
    - `--mode paper --free`（只有摔倒才结束）：ladder_68、run_forward、posts_switch 在 1–4 s 内真摔；right_45_walk 跑到结尾但比参考低 0.8 m、漂 3–4 m；DB_00197 两次都跑完；ladder_46 两次里一次跟完整段（最大高度偏差 0.26 m）。结论：主要是上台阶 / 撑上去的动作没学会，不是 0.25 m 高度终止截短回合造成的。待查：片段采样比例、世界模型在这些片段上的误差。
  - 底层控制统计（判断要不要换 BeyondMimic 的 kp / kd / 力矩上限 / 动作缩放）：`replay_episodes --mode robust --extra --episodes 2`，全部 295 段（590 回合，训练终止条件），分析脚本 `/data/miku/scratch/20261208_g1_stage1_render/ctrl_stats.py`，输出 `diag/ctrl_stats/`（`stats.txt`）。跑完片段的回合：上台阶 / 上楼梯类 21/124，梯子 4/20，带台阶的 run / walk 0/158，窄落脚点 96/226，其他 31/62。
    - 力矩上限不是瓶颈：顶到上限（≥ 98 %）的步数占比除踝 pitch 外都 ≤ 0.6 %；hip_roll |τ| p95 34–49 N·m（上限 88），占比 ≤ 0.2 %，改成 139 不会有实质变化；膝 p95 约 38 N·m（上限 139）。只有踝 pitch 接近上限（上台阶类 3.5 %，p95 45/50 N·m），BeyondMimic 的踝上限也是 50。
    - 动作范围不是硬限制：策略输出 |a| 能到 6–7（梯子膝 p95 6.2，起身类髋 pitch p95 6.7）。但在上台阶和 run / walk 片段上，髋 / 膝输出比对准参考所需的小（上台阶膝 p95 2.6 vs 4.8，run / walk 2.2 vs 3.3），和“抬脚低”一致；策略在别的片段能输出大动作，说明是没学会，不是缩放 0.25 够不到。
    - 阻尼：膝 kd·|q̇| p95 在上台阶类为 29 N·m（p99 46），现增益下力矩没饱和，策略能补偿；换 BeyondMimic kd（膝 6.31，约 2 倍）后这一项会翻倍，那时才值得加速度目标。
    - 采样：79 段带台阶的 run / walk 片段里 44 段属于 `climbing`（时间占比 11.4 %，共 49 段）、35 段属于 `steps`（7.6 %，共 47 段），按段数折算约占训练时间的 16 %（段数占 27 %）；作为对比，balance_beams 12 段占 15 %。
  - 改动（12-08，这个 run 之后）：G1 hip_roll 力矩上限 88 → 139 N·m（`tasks/acp/config/g1/acp_tracking_cfg.py`）。88 是作者 playground MJCF 的 ctrlrange，hip_roll 用的是 7520-22 电机（同膝），BeyondMimic 和 `runner.SM_MOTORS` 都是 139；`effort_limit` 会覆盖 MJCF 关节上的 `actuatorfrcrange`。上面的统计表明它不是瓶颈，只是改对数值；之后的 G1 run 都用 139，和 g1_acp_v2_s1 不完全可比。
- 结论 / 后续：三个阶段能正常训完，平地 / 箱子 / 沟 / 下行地形 / vault 学得好；梯子完全没学会（Stage 1 跟参考 20 %，Stage 3 0 %），窄落脚点（梅花桩、平衡木、pallets、discrete_platforms）在 Stage 1 就只有约 10 %；跑步片段占 295 段里的 79 段、几乎全失败，先查这批参考数据（穿模帧）再决定是否留在训练集。待做：Stage 1 paper 模式 clip 评测（排除噪声影响）；worktree `InstinctMJ-g1v2_s1` 等交互查看 / 补评测结束后删。

#### progress_g1_v24_s3：goal_progress γ = 1 + 修正价值上界后的 Stage 3 全量重训，cdist / nocdist 两路（12-05 17:49 起，4090-48-4 GPU3 / GPU0）
- 代码：`80d124e`（`acp_reconstruct`）。服务器固定 worktree `/data/miku/work/InstinctMJ-progress-g1`（分离 HEAD，训练期间不动；RP1 模型读 `~/rp1_resources/acp_rp1`，worktree 里没有副本）。
- 数据：混合 v24。起点：gripsoft_term v24 两路 Stage 2 的 `model_10000.pt`（`/data/miku/runs/ckpt/gripsoft_term_v24_s2/{cdist,nocdist}/`），和 progress_v24_s3 相同。
- 两个 run（只跑 Stage 3，seed 1，2048 个环境，10000 次迭代，每 500 次存盘）：

  | run（launch 日志名） | 卡 | 启动 | contact_target_dist | `--agent.experiment-name` |
  |---|---|---|---|---|
  | `progress_g1_v24_s3_cdist` | GPU3 | 17:49:50 | 开（默认） | `rp1AcpStage3V1_progressg1_v24_cdist` |
  | `progress_g1_v24_s3_nocdist` | GPU0 | 17:49:50 | 关（`ACP_CONTACT_DIST=0`） | `rp1AcpStage3V1_progressg1_v24_nocdist` |

- 开关：除上表外全是默认：`ACP_S3_PROGRESS=3000`、`ACP_S3_PROGRESS_GAMMA=1`（本次要验证的）、`ACP_GRASP=policy`、连续握力开、`ACP_GRIP_EFFORT=-0.5`、`ACP_ARM_POSTURE` 默认权重、Stage 3 保留回放 20 %。
- 启动方式：接替 progress_v24_s3 的两张卡，中间不让卡空出来（服务器脚本 `/data/miku/runs/chain/progress_handover.sh`）：新 run 先在同一张卡上启动，等它的进程出现在卡上（约 0.5 GB，旧 run 约 43 GB，卡 49 GB）再给旧 run 发 SIGTERM；旧 run 15 s 内存完 `model_3799.pt` 退出，两张卡全程只有自己的进程。
- 验证什么：进度项变成纯进度差后，梯子（和高台阶）的 `terrain_level` 能不能离开 0、goal 评测里梯子是否不再全是 15 s 超时；其他地形不比对照差。
- 对照：`rp1AcpStage3V1_gripsoft_term_v24_{cdist,nocdist}`（a93ac8a，无 goal_progress，跑满 10000 次）；`rp1AcpStage3V1_progress_v24_{cdist,nocdist}`（γ 0.99，只到 it 3799）。相对 gripsoft_term 还多了 66076e9（arm_posture 豁免规划器手部目标），不是严格单变量。
- 日志：`/data/miku/runs/launch/progress_g1_v24_s3_{cdist,nocdist}.log`；产物：`/data/miku/work/InstinctMJ-progress-g1/logs/instinct_rl/<experiment-name>/`。
- 结果：待补。
- 结论 / 后续：待补（跑完后做 goal / clip / 梯子评测）。

#### progress_v24_s3：goal_progress 下的 Stage 3 全量重训，cdist / nocdist 两路（12-05 15:27 起，4090-48-4 GPU3 / GPU0）
- 代码：`051f469`（`acp_reconstruct`，= ef086b1 的 goal_progress + NameError 修复）。服务器固定 worktree `/data/miku/work/InstinctMJ-progress-run`（分离 HEAD，训练期间不动；调试用另一个 worktree `InstinctMJ-progress`）。
- 数据：混合 v24（`/data/miku/datasets/acp/..._amassstairs_v24`）。起点：gripsoft_term v24 两路 Stage 2 的 `model_10000.pt`（从 4090-48-1 拷到 `/data/miku/runs/ckpt/gripsoft_term_v24_s2/{cdist,nocdist}/`，各带 `acp_state_10000.pt`、`params/`、`git/`）。
- 两个 run（只跑 Stage 3，`Instinct-ACP-Stage3-RP1-v1`，seed 1，2048 个环境，10000 次迭代，每 500 次存盘）：

  | run（launch 日志名） | 卡 | 启动 | contact_target_dist | `--agent.experiment-name` |
  |---|---|---|---|---|
  | `progress_v24_s3_cdist` | GPU3 | 15:27:28 | 开（默认） | `rp1AcpStage3V1_progress_v24_cdist` |
  | `progress_v24_s3_nocdist` | GPU0 | 15:27:34 | 关（`ACP_CONTACT_DIST=0`） | `rp1AcpStage3V1_progress_v24_nocdist` |

- 开关：除上表外全是默认：`ACP_S3_PROGRESS=3000`（本次要验证的新项）、`ACP_GRASP=policy`、连续握力开、`ACP_GRIP_EFFORT=-0.5`、`ACP_ARM_POSTURE` 默认权重（-2，含 66076e9 的规划器手部目标豁免）、Stage 3 保留回放 20 %。
- 启动方式：卡被别人的短任务反复占用，`fleet/launch.sh` 来不及，改用服务器上的守候脚本 `/data/miku/runs/chain/progress_watch.sh`（每秒查一次，一张卡连续两次"没有进程、显存 < 600 MiB、利用率 < 10 %"才用，不碰有别人进程的卡），启动后两张卡上都只有自己的进程。
- 验证什么：加了 3D 势函数后梯子（和高台阶）的 `terrain_level` 能不能离开 0、goal 评测里梯子是否不再全是 15 s 超时；平地 / 其他地形的速度和成功率不能比旧 run 差。
- 对照：`rp1AcpStage3V1_gripsoft_term_v24_{cdist,nocdist}`（a93ac8a，同一批 Stage 2 checkpoint、同样 10000 次，无 goal_progress）。除 goal_progress 外，新 run 还多了 66076e9（arm_posture 豁免规划器给了手部目标的手臂），不是严格单变量。
- 注意：启动时 `check_stage3` 的 env / 想象对拍还没跑完（用户要求先占卡启动），对拍结果见改动记录里 goal_progress 一节；对拍不过就停掉重跑。
- 对拍结果（16:39）：`goal_progress` 相对差 0；16:07 那次唯一的失败项 `track_planned_contact`（0.251）是对拍脚本没带冻结落点，和本次改动无关、不影响训练，补上后 `check_stage3` 全部通过（见改动记录第一节）。两个 run 不用停。
- 日志：`/data/miku/runs/launch/progress_v24_s3_{cdist,nocdist}.log`；产物：`/data/miku/work/InstinctMJ-progress-run/logs/instinct_rl/<experiment-name>/`。
- 中途快照（it 2210，约 17:05，tensorboard 最近 5 个点的均值，**不是结果**；对照是旧 run 在同一迭代数的值）：

  | run | 梯子等级 | 平均等级 | stairs_up | walled_stairs_up | 想象 move2goal | standatgoal | goal_progress |
  |---|---|---|---|---|---|---|---|
  | progress cdist | 0.00 | 4.99 | 5.70 | 4.48 | 31.4 | 8.31 | −16.4 |
  | progress nocdist | 0.00 | 5.12 | 6.18 | 5.40 | 31.6 | 8.56 | −16.6 |
  | gripsoft_term cdist（对照） | 0.00 | 5.14 | 6.68 | 5.80 | 31.2 | 8.27 | – |
  | gripsoft_term nocdist（对照） | 0.00 | 5.16 | 6.71 | 5.53 | 31.1 | 8.34 | – |

  到这一步梯子等级还是 0，其他地形和对照差不多（上楼梯两项略低，还在单次波动范围内，不下结论）。
- 结果：没跑完。12-05 17:50 两路都停在 it 3799（SIGTERM 后正常存盘 `model_3799.pt`），被 progress_g1_v24_s3 取代。停止时（it 3790，tensorboard 最近 5 个点的均值）：

  | run | 梯子等级 | 平均等级 | stairs_up | walled_stairs_up | 想象 move2goal | standatgoal | goal_progress |
  |---|---|---|---|---|---|---|---|
  | progress cdist | 0.00 | 5.70 | 7.03 | 6.23 | 32.4 | 7.72 | −15.3 |
  | progress nocdist | 0.00 | 5.77 | 7.53 | 6.94 | 32.2 | 8.00 | −15.6 |

- 结论 / 后续：γ = 0.99 的势函数形式到 it 3799 梯子等级一直是 0，进度项均值一直是负的（约 −15.5）；没有跑完，不能说它最终学不会梯子。改成 γ = 1 重跑（80d124e，上一节）。checkpoint（`model_*.pt`、`acp_state_*.pt`，共 1.6 G）12-05 18:10 按用户要求删除（4090-48-4 的 `/data` 只剩 13 G），不能再续训或评测；tensorboard 曲线、`params/`、`git/` 留在 `/data/miku/work/InstinctMJ-progress-run/logs/instinct_rl/rp1AcpStage3V1_progress_v24_{cdist,nocdist}/`（各 9 M）。

#### gripsoft_term：连续握力 + 握力消耗 + Stage 1 同事终止条件，Stage 1 全量训练（12-04 21:09 起，4090-48-1 GPU5 / GPU6 / GPU7）
- 代码：`a93ac8a`（`acp_reconstruct`，含 2c7dbd3 / 8d4a2c9 的连续握力和握力消耗、26ef9ef 的 Stage 1 终止条件）。服务器 worktree `/data/miku/work/InstinctMJ-gripsoft-term`（分离 HEAD，除未跟踪的 `MUJOCO_LOG.TXT` 外干净）。`fleet/launch.sh --mode train` 启动，只跑 Stage 1（`Instinct-ACP-Track-RP1-v1`），seed 1，4096 个环境，每 500 次迭代存盘。
- 三个 run：

  | run（launch 日志名） | 卡 | 启动 | 数据 | contact_target_dist | 迭代 | `--agent.experiment-name` |
  |---|---|---|---|---|---|---|
  | `gripsoft_term_v24_s1_cdist` | GPU5 | 21:08:53 | 混合 v24（`..._amassstairs_v24`） | 开（默认） | 30000 | `rp1AcpTrackV1_gripsoft_term_v24_cdist` |
  | `gripsoft_term_v24_s1_nocdist` | GPU6 | 21:09:11 | 混合 v24 | 关（`ACP_CONTACT_DIST=0`） | 30000 | `rp1AcpTrackV1_gripsoft_term_v24_nocdist` |
  | `gripsoft_term_ladderonly_s1_long` | GPU7 | 21:09:28 | `exp_v24_ladder_only`（只有梯子） | 开（默认） | 15000 | `rp1AcpTrackV1_gripsoft_term_ladderonly_long` |

- 开关：除上表外全是默认：`ACP_GRASP=policy`、`ACP_GRASP_SOFT` 开（连续握力）、`ACP_GRIP_EFFORT=-0.5`、`ACP_STAGE1_TERMS=1`。
- 日志：`/data/miku/runs/launch/<run 名>.log`；产物：`/data/miku/work/InstinctMJ-gripsoft-term/logs/instinct_rl/<experiment-name>/`。
- 验证什么：连续握力和握力消耗在 Stage 1 新终止条件下，是否让手不再一直握死、梯子能不能爬（看 `held_of_eligible`、握力、`at_cap` 和梯子失败占比）；v24 上有 / 无 `contact_target_dist`；梯子专练一路单看梯子。
- 对照：旧硬开关的 `rp1_gpolicy_{cdist,nocdist}_s1`（4078904，v23，旧终止条件，数字见 12-04「RP1 连续握力与握力消耗」一节）。数据集、终止条件和握法三处都不同，不是单变量对照；只有同一设置下的 cdist 对 nocdist 是干净对照。
- 日志里 `ladder it N …` 一行的含义：`term` = 梯子片段已结束回合中以失败结束的占比（各梯子族取平均，越低越好）；`eligible` = 参考手标签为"握"的手-步占比；`held_of_eligible` = 其中实际握住的占比；`force` = 握住时的平均握力（N）；`at_cap` = 握力顶到上限的占比；`slips/held` = 滑脱 / 握住（`grasp/slips_per_held`）。
- 中途快照（12-04 23:30，已跑约 2.3 h，**不是结果**）：

  | run | it | ladder term | eligible | held_of_eligible | force | at_cap | slips/held |
  |---|---|---|---|---|---|---|---|
  | v24 cdist | 11360 | 0.850 | 0.175 | 0.694 | 150 N | 0.377 | 0.0005 |
  | v24 nocdist | 11260 | 0.747 | 0.214 | 0.518 | 117 N | 0.359 | 0.0007 |
  | ladderonly long | 12390 | 0.448 | 0.623 | 0.647 | 113 N | 0.306 | 0.0008 |

- 后续阶段：两路 v24 的 Stage 1 跑完后接着跑了 Stage 2（12-05 03:16 / 03:18 起，GPU5 / GPU6，10000 次，07:01 结束，`rp1AcpStage2V1_gripsoft_term_v24_{cdist,nocdist}`）和 Stage 3（07:02 起，10000 次，11:08 / 11:13 结束，`rp1AcpStage3V1_gripsoft_term_v24_{cdist,nocdist}`）。Stage 3 还没评测。
- 训练日志末 500 次迭代的均值（tensorboard，`logs/eval/gripsoft_term_v24_s2_m10000/tb.json`）：

  | | S1 cdist | S1 nocdist | S2 cdist | S2 nocdist |
  |---|---|---|---|---|
  | 梯子失败占比（`sim/terminated_fraction/ladder_v5`） | 0.383 | 0.496 | 0.369 | 0.425 |
  | `grasp/held_of_eligible` | 0.623 | 0.579 | 0.233 | 0.214 |
  | 握力 `grasp/force_mean_N` | 115 N | 124 N | 61 N | 61 N |
  | `grasp/at_cap_frac` | 0.300 | 0.374 | 0.445 | 0.472 |
  | `grasp/close_cmd_frac` | 0.194 | 0.126 | 0.075 | 0.053 |

  S1 和 S2 的失败集不同（Stage 1 是同事的终止条件，高度差 0.25 m；Stage 2 是 1.0 m），第一行不能跨阶段比。`close_cmd_frac` 旧硬开关是 0.834 / 0.959。
- 结果（12-05 10:14–11:12，4090-48-1 GPU0–3，`eval_tracker --mode robust`，从片段开头起步，无 unfinished；S1 = m30000，S2 = m10000；`plan` = Stage2 任务读规划器接触，`ref` = Track 任务读参考接触，`置空` = `eval_tracker_targets.py none`；失败集都是 Stage 2 / 3 的评测失败集；脚本 `logs/eval/gripsoft_term_v24_s2_m10000/eval_gst.sh`）：

  全部 720 段 × 4 回合，成功率（括号内 strict）：

  | | cdist | nocdist |
  |---|---|---|
  | S1 参考接触 | 0.709 (0.357) | 0.687 (0.353) |
  | S2 规划器接触 | 0.685 (0.264) | 0.655 (0.257) |
  | S2 参考接触 | 0.686 (0.266) | 0.650 (0.260) |
  | S2 接触目标置空 | 0.626 (0.242) | 0.604 (0.235) |

  梯子 28 段 × 8 回合（224 回合），成功率（括号内 strict）：

  | | cdist | nocdist |
  |---|---|---|
  | S1 参考接触 | 0.871 (0.138) | 0.701 (0.121) |
  | S2 规划器接触 | 0.589 (0.000) | 0.549 (0.000) |
  | S2 参考接触 | 0.580 (0.004) | 0.518 (0.000) |
  | 梯子专练 S1 m15000（`gripsoft_term_ladderonly_s1_long`，只有 cdist 一路） | 0.826 (0.612) | – |

  - S1 梯子按梯型（cdist / nocdist）：lean20 0.688 / 0.604，lean25 0.844 / 0.594，lean25_s08 0.979 / 0.875，lean30 0.953 / 0.750。
  - 分来源成功率（S1 → S2 规划器接触，cdist）：下降的是 ladder 0.875 → 0.634、beam 0.750 → 0.518、lafan 0.981 → 0.877；上升的是 amass_stairs 0.696 → 0.736、box50 0.770 → 0.799、stairs 0.728 → 0.779、stepstones 0.750 → 0.838；climb_yzq 0.25 → 0.31、vault 0.21 → 0.17 仍然很低。（全量这一轮里梯子只有 112 回合，和上面 224 回合的那一行差几个点属于抽样波动。）
  - 接触目标置空（S2，cdist / nocdist）：总体掉 6 / 5 个点；ladder 0.634 → 0.321 / 0.536 → 0.161，box50 0.799 → 0.622 / 0.760 → 0.546，stairs 0.779 → 0.529 / 0.794 → 0.478；lafan、parkour、vault 基本不变。
  - 梯子回放（28 段 × 2 回合，每路 56 回合；`replay_episodes` 用任务自己的终止条件，S1 是 Stage 1 的 0.25 m 高度阈值）：S1 成功 51 / 56、40 / 56，S2 规划器接触 32 / 56、25 / 56，失败几乎都是 `base_pos_too_far`。成功回合里握住时的平均握力 S1 是 104 / 128 N，S2 是 34 / 46 N；S2 骨盆比参考平均低 0.20–0.23 m（成功）和 0.43–0.46 m（失败）。S2 参考接触的回放（3 / 56、0 / 56）是 S2 策略套 Stage 1 阈值的结果，和上表不可比。
  - 非梯子 12 段 × 2 回合的回放：S1 13 / 24、9 / 24，S2 规划器接触 13 / 24、13 / 24；梅花桩 5 段和 `pko001_low_01` 基本走完，`or_climb` 两段和 `beyond_reverse_vault` 全部失败。
  - `eval_gst.sh` 里的 "sc" 回放点了 v24 已删除的 `php_highclimb_run_forward_1.2s_step0.8s`，四个任务的这一步都报 `ValueError`（跟踪评测不受影响）；用 `gst2.sh` 换成 v24 里存在的 12 段重跑，Stage 2 的渲染用 `par.sh` 16 段并行。4090-48-1 没有 ffmpeg，并排对比用 `bin/ffmpeg` 软链到环境里的 imageio_ffmpeg 二进制（`sbs_par.sh`）。
- 结论：
  - 梯子在 Stage 1 能爬了：0.871 / 0.701，旧硬开关的 `rp1_gpolicy_{cdist,nocdist}_s1` 是 0 / 224。数据集、终止条件、握法三处都变了，不能归因到其中某一项。手也不再一直握死（`close_cmd_frac` 0.19 / 0.13 对 0.83 / 0.96）。
  - `contact_target_dist` 在梯子上有用：S1 高 17 个点（四种梯型都是 cdist 高），S2 高 4–6 个点；全量上高 2–3 个点。
  - Stage 2 在梯子上比 Stage 1 低约 30 个点，strict 为 0，握力约减半，骨盆落后于参考；规划器接触和参考接触结果一样，所以掉的这部分不是规划器的问题。全量上 Stage 2 只比 Stage 1 低 2–3 个点。
  - 这一版的 Stage 2 控制器在用接触目标：置空后梯子、箱子、楼梯各掉 18–38 个点。gpolicy_s23 的 Stage 2（nocdist）置空只掉 3 个点（0.637 → 0.606）。
  - 混合训练的 S1 梯子成功率（0.871）不低于梯子专练 m15000（0.826），但 strict 低很多（0.138 对 0.612），即四肢跟踪更松。
- Stage 3 m10000 的结果（12-05 11:20–13:56，4090-48-1 GPU 0–3）：
  - 目标地形（`eval_goal`，17 类 × 10 级 × 50 回合 = 8500 回合）：paper 总体 cdist 0.607 / nocdist 0.675，robust 0.578 / 0.641；去掉训练里没有的 getup 后 paper **0.645 / 0.717**、robust 0.614 / 0.681。gpolicy_s23 的同口径是 nocdist paper 0.643 / robust 0.580，**nocdist 高 7–10 个点，cdist 持平或略低**。
  - 分地形（paper，cdist / nocdist）：平台 1.00 / 1.00，上楼梯 0.93 / 0.96，下楼梯 1.00 / 1.00，墙梯上 0.72 / 0.78，墙梯下 0.97 / 0.99，上平台 0.97 / 1.00，缺口 0.89 / 1.00，箱子下行 1.00 / 1.00，不均匀攀爬 0.84 / 0.93，撑越 0.68 / 0.88；**梯子 0 / 0、getup 0 / 0**；平衡木 0.09 / 0.22，梅花桩 0.28 / 0.42，双石 0.04 / 0.13，离散平台 0.17 / 0.32。上箱台 nocdist 到 7 级还有 0.94（8 级 0.58），cdist 7 级 0.38、8 级 0.14。
  - 梯子为什么还是 0：0 级梯子地形上 100 % `goal_time_out`，最后距目标中位 2.18 m；`diag_ladder_s3.py`（60 s × 8 环境）里全程 `held=0`（一次都没抓住），骨盆峰值只上升 0.86 m，停在目标下方约 2.15 m。训练课程里梯子等级全程 0，`grasp/goal_held_frac` 末 500 次 0.068（cdist）/ 0.024（nocdist）且仍在下降。
  - 训练曲线（末 500 次迭代）：平均地形等级 6.02 / 6.15（平衡木 0.40 / 0.39，梅花桩 1.95 / 2.52，双石 0.002 / 0.048，离散平台 0.92 / 1.44，上箱台 6.23 / 7.07）。
  - 片段口径（`eval_tracker --mode robust`，720 段 × 4）：参考接触 S3 为 0.632 / 0.630（strict 0.266 / 0.267），规划器接触 0.626 / 0.628（strict 0.263 / 0.272）；比 Stage 1（0.709 / 0.687）低 6–8 个点，比 Stage 2（0.685 / 0.655）低 2–6 个点。分来源（规划器接触）：梯子 0.366 / 0.027，平衡木 0.70 / 0.80，箱子 0.81 / 0.90，台阶 0.75 / 0.63，lafan 0.79 / 0.83；climb_yzq 0.26 / 0.31、vault 0.17 仍低。
  - 梯子 28 段 × 8（规划器接触）：cdist 0.348（survive 0.455），**nocdist 0.022**（survive 0.094）；按梯型 cdist lean20 / lean25 / lean25_s08 / lean30 = 0.29 / 0.31 / 0.44 / 0.36，nocdist 0 / 0 / 0.10 / 0。
  - 回放（28 段 × 2）与非梯子 12 段 × 2 已录，渲染按梯子 4 段 + 非梯子 12 段的第 0 回合。
  - 规律：**cdist 与 nocdist 在 S1 与 S3 上正好相反**——S1 梯子 cdist 好（0.871 对 0.701），S3 目标地形 nocdist 好（0.717 对 0.645），而 S3 梯子 cdist 远远好于 nocdist（0.348 对 0.022）。
  - 梯子学不会的一个直接原因是 Stage 3 里手部只剩惩罚：`track_grasp` 在 Stage 3 权重为 0（`apply_policy_grasp(stage3=True)`），`grip_effort` −0.5 所有环境都在，另加 `arm_posture`（默认 −2.0，只豁免"已经在接触"的手臂）把没有接触的手臂往默认姿势拉；见「改动记录」2026-12-05 一节。
  - 渲染：目标地形视频用 `render_goal`（17 类 × 3 级，48 段 / 路），回放视频用 `par3.sh` 16 段并行、并排对比用 `sbs_par.sh`（`bin/ffmpeg` 软链）。
- 产物：服务器 `/data/miku/runs/diag_gripsoft_term/`（JSON、`replay_{s1,s2plan,s2ref,s3plan}_{cdist,nocdist}/`、`videos_{s1,s2plan,s3}/{cdist,nocdist,sbs}`）；本地 `logs/eval/gripsoft_term_v24_s1_m30000/`（S1 的 JSON，`videos_s1_m30000/{cdist,nocdist,sbs}/` 各 16 段）、`logs/eval/gripsoft_term_v24_s2_m10000/`（S2 的 JSON、tb.json、脚本，`videos_s2plan_m10000/{cdist,nocdist,sbs}/` 各 16 段）和 `logs/eval/gripsoft_term_v24_s3_m10000/`（S3 的 JSON、目标地形 `videos_goal/` 各 49 段、回放 `videos_s3plan_m10000/{cdist,nocdist,sbs}/` 各 16 段）。视频是梯子 4 段 + 非梯子 12 段的第 0 回合。

#### gpolicy_s23：rp1_gpolicy_{cdist,nocdist}_s1 的 Stage 2 / 3 结果，Stage 3 是跟随规划器还是靠自己的扫描（12-04 分析）
- 代码 / 数据：4078904（worktree `/data/miku/work/InstinctMJ-gpolicy-4078904`），v23；两路 Stage 2 各 10000 次迭代跑完；nocdist Stage 3 10000 次跑完；**cdist Stage 3 在 CUDA graph 捕获时崩了**（`contact_target_distance` 里 `torch.as_tensor(axis_weights)` 是从主机的拷贝，capture 时不合法），没有留下 checkpoint，`8d4a2c9` 已修，但没重跑。
- 训练曲线（tensorboard，10000 次迭代）：

  | | S2 cdist | S2 nocdist | S3 nocdist |
  |---|---|---|---|
  | 规划器 occ_acc / top1_err [m] | 0.957 / 0.183 | 0.955 / 0.178 | 0.958 / 0.160 |
  | 规划器 replay 正样本率 | 0.147 | 0.152 | 0.167 |
  | 梯子：目标有效率 / 握住比例 | 0.104 / 0.342 | 0.067 / 0.478 | 0.038 / 0.568 |
  | 每回合终止比例 / 回合长 | 0.49 / 129 步 | 0.47 / 129 步 | 0.42 / 402 步 |

  - 两路 Stage 2 里梯子片段都以 `base_pos_too_far` 结束（0.76 / 0.75），即规划器给的足部目标也带不动爬梯。
  - Stage 3 课程地形等级（0–9，训练 arena）：平台 / 楼梯 / 墙梯 / 缺口 / 上箱台等 9 种到 8–9 级；`box_ascent` 卡在 6.2（7–9 级成功率 ≈ 0）；beam 0.45 级、pallets 2.7、discrete_platforms 1.1、double_stones 0.04；**ladder 全程 0**（`stumble_train_true_rate/ladder` 0.094，是摔倒头最活跃的地形）。
- 同口径跟踪评测（`eval_tracker --mode robust`，全部 809 条片段从片段开头 × 4 回合，无 unfinished；S1 = m30000 读参考接触，S2 / S3 = m10000，`plan` = Stage2 任务读规划器接触，`ref` = Track 任务读参考接触，即纯控制器）：

  | | cdist | nocdist |
  |---|---|---|
  | S1 参考接触 | 0.676 (strict 0.316) | 0.652 (0.304) |
  | S2 规划器接触 | 0.612 (0.259) | 0.637 (0.231) |
  | S2 参考接触 | 0.604 (0.248) | 0.630 (0.235) |
  | S3 规划器接触 | – | 0.596 (0.231) |
  | S3 参考接触 | – | 0.586 (0.238) |
  | S1 接触目标置空 | – | 0.574 (0.209) |
  | S2 接触目标置空 | – | 0.606 (0.216) |
  | S1 足部目标后移 15 cm | – | 0.656 (0.290) |
  | S2 足部目标后移 15 cm | – | 0.615 (0.222) |

  - 从 S2 开始，**规划器接触和参考接触几乎一样**（nocdist 0.637 对 0.630），说明 Stage 2/3 的控制器已经不靠参考接触；Stage 3 比 S2 掉 4 个点，主要掉在 amass_stairs / beam / stepstones，box / stairs 反而更好。
  - 规划器接触下的分来源成功率（nocdist，S1 / S2plan / S3plan）：amass_stairs 0.775 / 0.840 / 0.710，box50 0.796 / 0.812 / 0.855，stairs 0.882 / 0.713 / 0.846，lafan 0.963 / 0.849 / 0.814，stepstones 0.865 / 0.885 / 0.784；ladder 三轮都是 0，climb_yzq 0.21–0.23，vault 0.17–0.21。
  - 足部迈步（机器人 / 参考的落脚次数）：S1 1.2–1.7，S2/S3 1.5–2.6，即 Stage 2/3 明显比参考多迈步（跟踪靠密集小步）。
- 目标地形评测（`eval_goal`，nocdist S3 m10000，16 类 × 10 级 × 100 回合 = 17000 回合）：paper 总体 **0.643**（去掉训练里没有的 getup），robust 0.580；16 个训练过地形 paper 0.683 / robust 0.616。ladder 0（1.0 `goal_time_out`，最靠近目标也只有 2.2 m），beam 20.6 %（fall 79 %），double_stones 6.3 %，discrete_platforms 30.0 %，pallets 39.5 %；`box_ascent` 7/8/9 级 = 16 / 0 / 0 %，和训练课程卡在 6.2 一致。
- 规划器依赖实验（`eval_planner_use.py`，nocdist S3 m10000，paper，16 类 × 10 级 × 25 回合 = 4000 回合 / 项，同一 seed；地形集与 eval_goal 相同）：

  | 干预 | 成功率 | 相对基线 |
  |---|---|---|
  | 规划器（基线） | 0.644 | – |
  | 接触目标全置零 | 0.628 | −1.6 pt |
  | 只删足部目标（= 全置零） | 0.627 | −1.7 pt |
  | 只留足部目标（= 基线） | 0.643 | 0 |
  | 只删肘 / 腕目标 | 0.642 | −0.2 pt |
  | 只留肘 / 腕目标 | 0.627 | −1.7 pt |
  | 用别的环境的指令 | 0.635 | −0.9 pt |
  | 足部目标前移 / 后移 15 cm | 0.637 / 0.587 | −0.7 / −5.7 pt |
  | 足部目标左移 / 右移 15 cm | 0.651 / 0.626 | +0.7 / −1.8 pt |
  | 策略扫描换成骨盆下一格（规划器仍读真扫描） | 0.480 | **−16.4 pt** |
  | 扫描换成骨盆下一格 + 目标全置零 | 0.424 | **−22.0 pt** |

  - 分地形：抹掉扫描后 stairs_up 0.91→0.56、gap 0.91→0.52、vault 0.84→0.57、box_ascent 0.71→0.35、uneven_climb 0.95→0.61；platform 0.97→0.78 但 walled_stairs_down 0.98→1.00、walkup_platform 0.98→0.97 基本不降。
  - 落脚跟随（=`shift` 后落脚点平移量 / 0.15 m，1 = 跟着目标走）：x 前移 −0.06~−0.09、x 后移 −0.11，y 左移 +0.02~+0.05、y 右移 +0.02~+0.08，**方向大多相反**，即脚几乎不跟规划器给的足部目标走。基线里落脚点本身比规划器目标滞后约 7 cm（lag 3 步）/ 2.5 cm（lag 8 步）。
  - 规划器给的手部目标在目标地形里几乎从不出现（有效率：踝 0.63 / 0.71，腕 0.01，其他 0），因为只有梯子有横杆可抓，而 Stage 3 在梯子上 0 成功——同事说的"规划器作用集中在手部"在我们的 Stage 3 目标地形上无法复现，反过来是**规划器整体几乎没作用**。
- 结论 / 后续：**我们也有这个问题，而且比同事说的更彻底**。Stage 3 过地形主要靠策略自己的 9×7（0.8 × 0.6 m）高度扫描 + 目标奖励，规划器整体只值约 1.6 个点（全在足部目标上，手部 0.2 个点），而且脚并不真的跟随规划器的足部目标；错误的规划器输出反而会明显拉低（后移 15 cm −5.7 pt，gap 0.91→0.54）。Stage 2 时控制器就已经不太依赖接触目标（规划器 vs 参考 0.637 vs 0.630），Stage 1 才是真的在用（置空 −7.8 pt，但足部目标后移 15 cm 不降反升，0.652→0.656，说明它用的也是"有没有接触 / 落在哪"这类粗信息，不是精确跟随）。这与 v23/v24 里梯子一直 0、规划器在梯子上也带不动是同一件事。
  - 可能的方向（未做）：① 加大 Stage 2 的 `eta` 比例 / 只在规划器有效的片段（梯子、攀爬、越障）上退火到 1，让 Stage 3 必须用规划器；② 缩小或去掉跟踪器的扫描（回到 5×3 之类）并在 Stage 3 给扫描加遮挡 / 延迟，断掉端到端通路；③ 在目标地形里加必须抓握的障碍（否则手部规划器没有检验场景）；④ 评测里直接把规划器摘掉，量"纯控制器 + 目标奖励"的差距作为这条通路的常规健康指标。
- 产物：服务器 `/data/miku/runs/launch/{rp1_gpolicy_*_s1,eval_s23_*,pu_*,tt_nocdist}.log`、`/data/miku/runs/diag_gpolicy/s23/*.json`；本地 `logs/eval/gpolicy_s23/`（评测 JSON、训练日志、汇总脚本 `trk.py` / `parse.py` / `rep.py`、启动脚本）。

#### rp1_gpolicy_cdist_s1 / rp1_gpolicy_nocdist_s1：策略自己抓放，有 / 无 contact_target_dist（12-04 02:51 起，4090-48-1 GPU4 / GPU7）
- 代码：4078904（固定 worktree `/data/miku/work/InstinctMJ-gpolicy-4078904`）；数据：`ACP_DATASET=/data/miku/datasets/acp/..._amassstairs_v23`（从 5090D-4 拷来，1618 个文件）；迭代：30000 / 10000 / 10000（`train_pipeline.sh` 默认），seed 1，`fleet/launch.sh --mode train`。
- 开关：两路都是 `ACP_GRASP=policy`（默认）和其他 `ACP_*` 的默认值（`ACP_EVAL_TERMS` / `ACP_EVAL_Z` 开，`ACP_CONTACT_TARGET` / `ACP_PLANNED_CONTACT` = surface 等）。`cdist` 这一路 `contact_target_dist` 开（默认，-2/m，轴权重 1,1,2）；`nocdist` 这一路 `ACP_CONTACT_DIST=0`。
- 启动脚本：`/data/miku/runs/gpolicy/run_{cdist,nocdist}.sh`；流水线状态：`/data/miku/runs/gpolicy/rp1_gpolicy_{cdist,nocdist}_s1/`；日志：`/data/miku/runs/launch/rp1_gpolicy_{cdist,nocdist}_s1.log`。
- 选卡：用户要求优先用本组卡和公共卡。本组 5090D-17 是新机器，还没部署：Python 环境要从 NAS 拉，拉不到，这次没用（已建好 `/data/miku` 并放了 v23）。5090D-2 GPU2/4 在拷数据的空档里被别人占了。最后用公共区 4090-48-1 的空卡，48 GB 显存，Stage 3 不会像 24 / 32 GB 卡那样 OOM。
- 验证什么：策略自己控制抓放（世界模型里学抓和放）能不能让梯子往上爬；`contact_target_dist` 在这个设置下有没有作用。
- 结果（Stage 1 m30000，robust 评测，从片段开头起步，`logs/eval/gpolicy_s1_m30000/eval_s1.sh`）：

  | 地形 | cdist | nocdist |
  |---|---|---|
  | 梯子 28 段 × 8 | 0 / 224 | 0 / 224 |
  | 梅花桩 ss_*（37） | 0.85 | 0.89 |
  | or_climb（53） | 0.61 | 0.57 |
  | PHP high / lowclimb（各 40） | 0 | 0 |
  | climbing_up_down（9） | 0 | 0.08 |
  | stepping 族合计（170） | 0.376 | 0.371 |

  - 梯子回放 56 个全部以 `base_pos_too_far` 结束（中位 9.7 / 10.3 s，片段长 21.5 s）。骨盆最大上升 0.05 / 0.25 m，同期参考已上升 1.00 / 1.24 m。`held_of_eligible` 0.55 / 0.80。
  - PHP high / lowclimb 全部以 `base_xy_too_far` 结束。
  - 视频：`logs/eval/gpolicy_s1_m30000/videos_s1_m30000/{cdist,nocdist,sbs}/`：每个 arm 有梯子 2 段（典型的 lean25_R_101、nocdist 最好的 lean20_R_002）和梅花桩 / climb 10 段，外加 cdist | nocdist 并排对比。
- 结论 / 后续：自己抓放没能让梯子往上爬。nocdist 握得更好，也多爬了一点，但离参考还远。一个原因是采样器把梯子的占比压到了约 3 %。已改成时长先验并换 v24（梯子 20 %，去掉学不会的 PHP climb，见改动记录 642c666），待重训。
- 产物：服务器 `/data/miku/work/InstinctMJ-gpolicy-4078904/logs/instinct_rl/rp1Acp{TrackV1,Stage2V1,Stage3V1}_rp1_gpolicy_{cdist,nocdist}_s1/`

#### steps_v16_all：v16_unify 各阶段的迈步指标（12-03 19:40–20:37，4090-48-4 GPU7）
- 代码：评测脚本 `~/InstinctMJ` 的 `eval_tracker.py`（b26eac9），被评的代码 `6130c3d`（worktree `/data/miku/work/InstinctMJ-v16unify`，
  `PYTHONPATH` 指向它）；数据：`..._amassstairs_v16`（595 段）；开关：`ACP_CONTACT_TARGET=surface ACP_PLANNED_CONTACT=surface ACP_GRASP=1
  ACP_EVAL_TERMS=1 ACP_EVAL_Z=1`；`--task Instinct-ACP-Track-RP1-v1 --mode paper --num-envs 512 --episodes 4`，即全部 checkpoint 都用**参考**
  接触指令跑。checkpoint：Stage 1 30k；Stage 2 3k / 5k / 7k / 10k（η_rew 0 / 0.5 / 1 / 1）；Stage 3 10k。
- 验证什么：yzq 的两个发现在我们这里是否成立：Stage 1 不迈步（A.73），交接后迈步消失（A.82）。
- 结果（落地次数比，双脚着地 机器人/参考，成功率）：

  | 族（段数） | S1 30k | S2 3k | S2 5k | S2 7k | S2 10k | S3 10k |
  |---|---|---|---|---|---|---|
  | ladder（28） | 0.75, 0.82/0.58, 0% | 0.68, 0.89/0.59, 0% | 0.77, 0.85/0.59, 0% | 1.13, 0.78/0.59, 0% | 1.18, 0.69/0.58, 0% | 1.20, 0.59/0.58, 0% |
  | stairs（34） | 0.96, 0.68/0.35, 62% | 1.03, 0.64/0.34, 63% | 1.19, 0.55/0.34, 93% | 1.19, 0.60/0.34, 75% | 1.17, 0.59/0.34, 75% | 1.34, 0.54/0.34, 71% |
  | stepping（355） | 1.10, 0.83/0.63, 75% | 1.19, 0.81/0.64, 68% | 1.26, 0.80/0.64, 74% | 1.25, 0.82/0.64, 72% | 1.38, 0.79/0.64, 72% | 1.40, 0.77/0.63, 76% |
  | walk（178） | 1.00, 0.71/0.62, 98% | 1.08, 0.79/0.66, 65% | 1.11, 0.74/0.63, 91% | 1.63, 0.65/0.64, 82% | 1.47, 0.66/0.64, 83% | 1.84, 0.57/0.63, 91% |
  | 全部 | 1.03, 0.77/0.62, 78% | 1.10, 0.80/0.64, 63% | 1.16, 0.77/0.62, 77% | 1.43, 0.74/0.63, 72% | 1.40, 0.72/0.63, 72% | 1.61, 0.67/0.62, 76% |
- 结论：
  - A.73 在我们这里**部分成立**：Stage 1 和交接前的 Stage 2，各族双脚着地都多于参考，楼梯 0.68 对 0.35、梯子 0.82–0.89 对 0.58，
    梯子上落地次数只有参考的 0.68–0.77。平地较轻（0.71 对 0.62）。
  - A.82 **不成立**：η_rew 升到 1 后我们的落地次数反而增加（全部 1.03 → 1.61），双脚着地降到接近参考，Stage 3 的 walk 落地次数比
    1.84，更像小碎步，而不是不迈步。
  - 梯子在每个 checkpoint 都是 0%，交接后脚的统计已接近参考，说明梯子失败不只是"脚贴着不抬"。
- 产物：4090-48-4 `/data/miku/runs/eval_steps_v16/*.json`（5090D-3、4090-9 上有同一批 checkpoint 的副本）。

#### rp1AcpTrackV1_cdist_cdist（12-03 20:53 起，4090-48-1 GPU7）
- 代码：`4429f9f`（worktree `/data/miku/work/InstinctMJ-cdist`，从 4090-1 的 `InstinctMJ-cdist@8a7ddfc` 用 `git format-patch` + `git am`
  搬过来，缺的 RP1 资源文件——`robot_24dof.xml`、`meshes/`，这两个不进 git——从同机的 `InstinctMJ-ladonly` 复制补齐）；数据：
  `exp_v16_ladder_only`；从头训，4096 env（默认，没传 `--num-envs`）；开关：`ACP_CONTACT_DIST=1`（`contact_target_dist`，-2/m，
  轴权重 1,1,2，截断 0.5 m）、`ACP_GRASP=1`、`ACP_CONTACT_TARGET=surface ACP_PLANNED_CONTACT=surface ACP_EVAL_TERMS=1 ACP_EVAL_Z=1`；
  `start_cdist.sh cdist`；Stage 1。GPU 7 原来跑着 `ladonly_ppo`（见下面一节），已训了约 6.5 小时、3 亿步左右，结论已经清楚（PPO 挂得住但
  不往上爬），用户决定停掉腾卡，`kill -TERM` 后 4 秒内正常退出，显存立刻清空；用 `fleet/launch.sh 4090-48-1 7` 启动 cdist，没有等待
  窗口被别人抢走。
- 对照：`ladonly_acp`（见下面一节，GPU 1，同机，同数据集，同样 4096 env，`ACP_CONTACT_DIST` 不存在/关闭，其余开关一致）——两者唯一的
  已知差异是 `901bdf9`（cdist 的基）到 `de12c09`（ladonly_acp 的基）之间的几个中间提交（`move2goal`、`arm_posture` 等），但那些都是
  Stage 3 goal env 专用的改动，这条 Stage 1 ladder-only 训练不会用到，可以当作同一套代码只差 `ACP_CONTACT_DIST` 这一个开关。本地
  `ctrl`（`ACP_CONTACT_DIST=0`、4096 env，和 cdist 严格对齐）还没有单独起——先用 `ladonly_acp` 顶替对照，缺口是 `ladonly_acp` 这个
  worktree 没有 `contact_target_dist` 代码本身（权重 0 等价于没有这一项，不是同一份代码跑出来的"关"状态），需要时再补一个真正对齐的
  `ctrl` run。
- 验证什么：全身 L1 距离惩罚能不能让"该抬脚/该抓下一根横杆时却不动"的情况变少（根因见上面"新增 contact_target_dist"一节），能不能让
  梯子的爬升表现好于 `ladonly_acp`。
- 结果：刚起（it 50，world model 预热阶段 `pi`/`v`/`imag_r`/`surv` 仍是 nan，正常现象），`ladder eligible 0.62 held_of_eligible 0.60
  force ~142N`；1.88 it/s，显存 26.6 GB / 48 GB，GPU 利用率 80%。还没有到可以看爬梯指标的阶段。
- 中间检查（12-03 22:5X，双方都在 model_10000.pt，约 1/3 训练进度）：用 `replay_episodes.py` 直接量脚的世界坐标 z 高度（不是对参考的误差），
  3 条梯子片段（lean20/lean25/lean30）× 3 次重复、同 seed，取每只脚 0.8 s 滑窗内最大抬升。两脚合计平均 max_lift：`ladonly_acp`（无惩罚）
  0.186 m，`cdist`（有惩罚）0.294 m；`ladonly_acp` 有 5/18 次几乎不抬脚（0.06-0.08 m，"卡住"模式），`cdist` 没有（最低 0.142 m）；
  最难的 lean30 片段上 `ladonly_acp` 3 次只撑 567/80/234 步就终止，`cdist` 3 次都撑到 608-610 步。方向上和设计目标一致，但样本小
  （9 段×2 脚）、checkpoint 还早（1/3），不是最终结论。脚本：`/data/miku/runs/diag_ladder/foot_lift.py`；数据：
  `/data/miku/runs/diag_ladder/footcmp_{ladonly,cdist}_m10000/`（GPU0，空闲卡，不占用两边训练本身的卡）。
- 结果（12-04 03:10 前后，两边都在 Stage 1 it 30000 结束；同一个 `eval_ladonly.sh acp`，eval_tracker robust，28 段梯子 × 8 = 224 回合）：

  | run | survive | success | strict | 爬升 中位 (m) | 末端 z 误差 中位 (m) | 末端 xy 中位 (m) | pelvis_fall |
  |---|---|---|---|---|---|---|---|
  | ladonly m19000 | 0.196 | 0.000 | 0.000 | 0.43 | 1.00 | 0.68 | 0.04 |
  | ladonly m24000 | 0.451 | 0.049 | 0.018 | 0.63 | 0.77 | 0.66 | 0.09 |
  | ladonly m30000 | 0.549 | 0.384 | 0.241 | 0.72 | 0.70 | 0.51 | 0.10 |
  | cdist m15000 | 0.152 | 0.013 | 0.004 | 0.28 | 1.00 | 0.59 | 0.18 |
  | cdist m19000 | 0.353 | 0.299 | 0.138 | 0.59 | 0.77 | 0.54 | 0.22 |
  | cdist m24000 | 0.357 | 0.339 | 0.183 | 0.55 | 0.77 | 0.47 | 0.20 |
  | cdist m30000 | 0.536 | 0.522 | 0.268 | 1.00 | 0.01 | 0.19 | 0.18 |

- 结论：`contact_target_dist` 让爬梯**学得更早、终点更准**。m19000/m24000 时 cdist success 0.30/0.34，ladonly 0/0.05——ladonly 那时的
  survive 大多是"撑到片段结束但没爬上去"（clip_end_z_far 0.2–0.4）。到 m30000 ladonly 追上一部分（success 0.38），cdist 仍领先
  （0.52，末端高度误差中位 1 cm 对 0.70 m，即一半以上回合真到顶），strict 差距小（0.27 对 0.24）。代价：cdist 的 pelvis_fall 一直是
  0.18–0.22，ladonly 是 0.04–0.10，摔倒更多。限制：单 seed，对照是 `ladonly_acp`（不是严格对齐的 `ctrl`），只看了 Stage 1。
- 产物：`4090-48-1:/data/miku/runs/launch/rp1AcpTrackV1_cdist_cdist.log`；checkpoint
  `/data/miku/work/InstinctMJ-cdist/logs/instinct_rl/rp1AcpTrackV1_cdist_cdist/2026-12-03_20-56-07_rp1AcpTrackV1_supermimic_GPU7/`
  （m15000/16000/17000/19000/24000/30000 另存在 `/data/miku/runs/diag_ladder/cdist_ckpts/`）；评测
  `/data/miku/runs/diag_ladder/cdist_m{15000,19000,24000,30000}/`、`ladonly_m30000_acp/`。

#### ladonly_acp / ladonly_ppo（12-03 约 14:20 起，4090-48-1 GPU1 / GPU7）
- 代码：de12c09（worktree `/data/miku/work/InstinctMJ-ladonly`）；数据：`exp_v16_ladder_only`（v16 的 28 段梯子）；从头训，4096 env；启动脚本 `start_ladonly.sh <acp|ppo>`。
- 验证什么：只练梯子时，ACP（世界模型）和 PPO（无模型）谁能学会爬梯，判断梯子 0% 是 ACP 的问题还是任务本身的问题。
- 结果（12-03 20:53 `ladonly_ppo` 已停，`ladonly_acp` 仍在跑；每小时评测一轮，eval_tracker robust）：第 1–4 轮两边 success 都是 0；
  ACP 的 survive 从 0 升到 0.03（第 3 轮）、0.20（第 4 轮），PPO 一直 0。
- 结论 / 后续：`ladonly_ppo` 训了约 6.5 小时 / 3 亿步，结论已经清楚（挂得住但不往上爬），用户决定停掉腾出 GPU 7 给 `rp1AcpTrackV1_cdist_cdist`
  （见上面一节）；`ladonly_acp` 不受影响，继续跑，兼作 `cdist` 的对照（4096 env、同数据集，差异见上面一节）。
- 产物：`4090-48-1:/data/miku/runs/diag_ladder/ladonly_r<k>_<acp|ppo>/`。

#### v16_unify Stage 3 m10000 评测（12-03，4090-15）
- 代码：6130c3d；和训练一样的开关。
- 验证什么：统一失败判定后三阶段训练的整体效果。
- 结果：eval_goal 总成功率 paper 0.567 / robust 0.502。≥ 80%：walkup_platform、box_descent、uneven_climb、box_ascent（L7 前）、vault；四种楼梯 45–60%（多是 15 s 超时，走得慢约 0.5 m/s、双臂前伸）；beam / pallets / discrete_platforms 低等级好、L4 以上 0–30%；double_stones 14% / 5%；梯子全 0（靠在梯子上不爬）。eval_tracker robust 总 0.533：梯子 0/224、楼梯 0.60、stepping 0.53、walk 0.61。
- 结论 / 后续：走得慢 → 953fc25（速度线性奖励）；双臂前伸/后伸 → 6c9374f（arm_posture）。
- 产物：`4090-15:/data/miku/runs/eval_v16s3/`；本地 `logs/eval/v16unify_s3_m10000/`（goal_grid 48 段视频）。

#### ladfix_ctrl / ladfix_nlr（12-03，4090-15 GPU0 / GPU1）
- 代码：348d9b5（worktree `InstinctMJ-nlr`）；v16 m22000 → 27000，梯子 ×8 的数据（exp_v16_ladx8）+ near 抓握；2048 env（24 GB 卡，不能和其他 ladfix 直接比）；nlr 加 `ACP_NO_LEG_RUNG=1`。
- 验证什么：膝盖碰中间横杆是不是爬不上去的原因。
- 结果：climb ratio ctrl 0.12 / nlr 0.07，脚都只抬约 0.25 m，nlr 从中段掉得更多（0.55 m）。
- 结论：膝盖-横杆间隙**不是**瓶颈，问题在学习侧（策略/世界模型）。

#### ladfix：label / near / near2fix / near400（12-03 凌晨起，5090D-4 GPU0、5090D-3 GPU6、5090D-4 GPU2、5090D-2 GPU0）
- 代码：099b36c（worktree `InstinctMJ-ladfix`），near2fix 用 0b08a93（`InstinctMJ-ladfix2`）；从 v16 m22000 续训到 27000 / 32000；数据 `exp_v16_ladx8`（梯子权重 ×8，占 59.5%）。near400 = near + `ACP_GRASP_FORCE=400`。
- 验证什么：抓握规则（只能抓标注杆 vs 抓最近的杆）和加大梯子采样能不能让策略爬梯。
- 结果：全部 0/224 成功。climb ratio 中位：label m27k 0.04 / m32k 0.09；near 0.13 / 0.17；near2fix m32k 0.16；near400 m27k 0.06。near 系列从中段滑落 0.12–0.17 m（label 0.32–0.55 m），双手同时抓住 0.3 vs 0.1。脚都卡在第 2 根横档（约 0.37 m）：参考每步跨两根，机器人髋屈只到 -19°（参考 -81°）。
- 结论 / 后续：只加梯子采样就开始抬脚；near 明显更好 → 4cfa351 设为默认。下一步候选：每步只上一根、放宽梯子高度终止、梯子课程。
- 产物：`/data/miku/runs/diag_ladder/eval_<tag>`；本地 `logs/eval/ladfix_near_m27000/`、`logs/eval/ladfix_near2fix_m32000/`。

#### v16_unify Stage 3 小缓冲区（12-03 中午，4090-2 / 4090-15）
- 代码：6130c3d；`--agent.planner-ref-budget-gb 2 --agent.planner-record-budget-gb 2.5`，2048 env。
- 验证什么：24 GB 的 4090 能不能跑 Stage 3。
- 结果：3 次启动全部在几分钟内 warp OOM（非 torch 部分约 9.9 GB，torch 峰值约 14 GB）。用户 12:30 决定放弃 4090 这一路。

#### rp1_acp_v16_unify_s1（12-02 20:55 起，5090D-3 GPU2；Stage 3 在 5090D-2 GPU7）
- 代码：6130c3d（worktree `/data/miku/work/InstinctMJ-v16unify`）；数据 v16；开关 CONTACT_TARGET / PLANNED_CONTACT = surface、GRASP=1、EVAL_TERMS=1、EVAL_Z=1（clip_end_z_far 0.25 m）；30000 / 10000 / 10000。
- 验证什么：统一失败判定 + 高度终止后的完整三阶段训练。
- 过程：Stage 3 在 5090D-3 启动时被别人趁空档占卡 OOM；4090-9 上也 OOM（24 GB 不够）；12-03 11:21 在 5090D-2 GPU7 续上，14:59 三阶段完成。
- 结果：Stage 3 末尾地形等级 5.33、goal 想象存活 0.99、梯子 term 0.80。Stage 1 m9000 梯子 0/224，任何位置都不抬脚（训练统计里约 10% 的"成功"来自随机起点）。评测见上面"v16_unify Stage 3 m10000 评测"。
- 产物：`5090D-2:/data/miku/runs/instinctmj/instinct_rl/rp1AcpStage3V1_rp1_acp_v16_unify_s1/2026-12-03_03-21-55_.../model_10000.pt`；本地 `logs/eval/v16unify_ladder_m9000/`、`logs/tb/5090D-3/v16_unify_s1_stage1/`。

#### diag_wm_grasp on v15 m9721（12-02 晚，4090-9 GPU2）
- 代码：ab9a2d4；2048 env × 300 步，26 万个 8 步窗口。
- 验证什么：抓握状态不在世界模型输入里，是不是梯子上世界模型误差大的原因。
- 结果：梯子窗口误差高 5–7 倍，但抓握力只解释单步残差约 1.5%。结论：不是主因，不优先把抓握加进世界模型。

#### rp1_acp_v15_zterm_s1（12-02 19:25 起，5090D-3 GPU1）
- 代码：1cc2c2d（worktree `InstinctMJ-v15zterm`）；数据 v15；开关同 v16，但 clip_end_z_far 是 0.5 m；30000 / 10000 / 10000。
- 验证什么：加高度终止后，能不能学会往上走（楼梯/箱子/梯子）。
- 结果：先在 5090D-4 GPU0 启动，9 秒后别人占卡导致 OOM，换到 5090D-3；21:01 停在 model_9721，被 v16_unify 取代（失败判定统一后的版本）。m9721 用于 diag_wm_grasp。
- 产物：本地 `logs/tb/5090D-3/v15_zterm_s1_stage1/`。

#### rp1_acp_v14_surf_eval_s1 和对照 v14_surf_s1（12-02 13:14 起，5090D-4 GPU0）
- 代码：Stage 1 用 34e30ae 启动，第 3310 次迭代时 worktree 切到 1ec18ae，再切到 dc96482（Stage 2/3 用它）；数据 v14；开关 surface / surface / GRASP=1 / EVAL_TERMS=1；30000 / 10000 / 10000。对照 v14_surf_s1 没开 EVAL_TERMS（跟踪终止）。
- 验证什么：用"和评测一致的失败标准"训练三阶段。
- 结果：对照到 11000 停，梯子 7%、梅花桩 22% 不失败，失败主要是骨盆高度差 > 0.25 m。eval 版 Stage 1 末尾训练统计：LAFAN 94%、box50 93%、AMASS 楼梯 84%、parkour 73%、stairs_v1 72%、平衡木 52%、梯子 35%、梅花桩 29%。但 m12000 评测梯子 0%（从没踩上第一根横档）；m30000 回放所有要抬高骨盆 > 0.3 m 的片段 0/32，训练统计的高成功率是"停在底下、不查高度"的假成功。
- 结论 / 后续：加高度终止（41d4d57、1e21479）；12-02 被停在 Stage 2 model_2000，改跑 v15_zterm。
- 产物：`5090D-4:/data/miku/runs/instinctmj/pipelines/rp1_acp_v14_surf_eval_s1/`；本地 `logs/eval/v14surf_eval_ladder_m12000/`、`logs/eval/v14surf_eval_s1_m30000/`。

#### rp1_ctt_{link,point,surface}_v11_s1（12-01 起，5090D-3 GPU1 / GPU5 / GPU6）
- 代码：575cc38（worktree `InstinctMJ-ctt`）；数据 v11；`ACP_GRASP=1`、`ACP_CONTACT_TARGET=<模式>`；30000 / 10000 / 10000。和 junhan 的评测共卡（用户同意）。
- 验证什么：track_contact_target 的三种目标形式哪个好。
- 结果：Stage 1 eval_tracker（615 段 × 8）robust：surface 0.688 > link 0.659 > point 0.636（paper 0.818 / 0.784 / 0.775），surface 赢在梯子和 parkour。Stage 3 eval_goal（paper）：link 53.0%、point 45.9%、surface 40.6%（surface m6000 53.2%），和 Stage 1 的排序相反；梯子都约 0（link 是用右臂撑平台扑上去的，不是爬梯）；只有 link 学会了 getup（82%）。Stage 3 跟踪比 Stage 1 差（parkour 走完 26/28/34 → 5/9/10）。surface S3 m10000 往左偏约 20°，来自跟踪器，根因是 move2goal 不约束方向。
- 结论 / 后续：surface 设为默认（d377327）；Stage 3 梯子平台加高（d129f51）、goal env 可抓杆（29aa975）、目标朝前（67beaf0）。
- 产物：报告本地 `logs/eval/ctt_ablation/REPORT.md`；视频 `logs/eval/ctt_goal/`、`ctt_goal_ladder/`、`ctt_s3/`、`ctt_s3_free/`、`ctt_stage1_replays/`、`ctt_ladder9/`、`ctt_planner_stats/`、`ctt_goal_test/`。

#### rp1_acp_v8_grasp_s1（11-30 起，机器不明，GPU1）
- 代码：不明。run 目录名是 `2026-11-30_08-49-47`，如果是 UTC 就是北京 16:49，紧跟 fd8d135（手指抓握的最后一个崩溃修复），推断用的是 fd8d135；数据 v8；`ACP_GRASP=finger`。
- 验证什么：DH116S 手指抓握能不能让策略爬梯。
- 结果：Stage 1 m25000 梯子片段几乎全部失败（本地评测视频只有 2 段 OK）。Stage 3 启动时崩溃：别的会话把 MOTION_FOLDER 改成了本机没有的 v10，pipeline 后面的阶段重新导入了最新代码。
- 结论：长 pipeline 一律用固定提交的 worktree + 显式 `ACP_DATASET`。e38f7da 写了"手接触为什么学不会"的分析。
- 产物：本地 `logs/instinct_rl/rp1AcpTrackV1_rp1_acp_v8_grasp_s1/`、`logs/eval/v8_grasp_s1_m25000_*`、`logs/eval/v8_grasp_s1_m6000/`。

#### acp_holdout_s1、v3w_s1 / v3w_s2（11-28 起，5090D-4）
- 代码：b41f9ee（worktree `InstinctMJ-holdout`，另带一个别的会话未提交的 return_clip_weights 改动）；数据 `..._v3_train`（1111 段）/ `_v3_holdout`（196 段）；v3w 两个种子在完整 v3 上训练；30000 / 10000 / 10000。
- 验证什么：策略是在记轨迹，还是能泛化到没见过的片段。
- 结果：三组 Stage 1 跑满，Stage 2 都在第 1001 次迭代 OOM（→ 428efb1 修复）。Stage 1 robust：训练集 0.342、留出集 0.301；见过这些片段的 v3w 两个种子在留出集上 0.349 / 0.323。"没见过"的影响约 -0.03，和种子之间的差别差不多。
- 结论：不是在记轨迹，是本身欠拟合。失败回放还发现了开头跳帧（→ 跳帧修复）、爬梯一只手悬空（RP1 没开镜像增强）、LAFAN 被世界系 foot_pos_too_far 误终止（→ a57603f）。
- 产物：`5090D-4:/data/miku/runs/instinctmj/eval/stage1_holdout/`。
