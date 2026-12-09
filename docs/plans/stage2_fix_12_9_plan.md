# Stage 1–3 接触修复：完整修改计划（方案乙 + 指令版接触项，2026-12-09）

状态：**已确认，待实现**。分支 `acp_origin_reconstruct_g1`，数据集 `sets/g1_main/v7`，机器 5090D-17。
奖励的现状和对齐方案的推导见 `stage12_rewards_aligned_12_9.md`；本文是实现用的完整计划，二者有出入时以本文为准。

## 0. 背景

依据：ACP-Restruct-G1（3ca7ab3）、PlannerPretrain-G1 A/B/C（eeadf99）、误报分析（`runs/instinctmj/eval/restructg1_fp_analysis/`）。

1. **退火后接触奖励断崖。** η_rew 到 1 时，接触相关正向权重从 10.5 降到 1.5、距离惩罚消失。规划器给了手目标，攀爬照样崩（10000 轮 24–34/104，膝盖接触归零）；梯子、攀爬上手的召回率（对第一阶段行为）退火后掉到 0.08–0.29。
2. **退火前后接触奖励形式不同**：第二阶段后半策略要现学一组第一阶段没见过的奖励。
3. **持续接触没有目标**：指令和事后标签都只认"75 步内的下一次着地"，手握横档、窗口内没有下一次着地时目标为空。
4. **足迹框太靠后**：规划器扫描和足迹框 x ∈ [−0.8, 0.8]，跟踪器扫描是 [−0.4, 1.2]；远处落点进框太晚。
5. **规划器输出会一两步抖动**：策略在第一阶段没见过；着地那一步碰上抖动，冻结目标会锁成空。
6. **规划器从零开始**：随机初始化时梯子上几乎不给手（预训练已验证有效）。

## 1. 目标

1. 三个阶段的接触目标用同一种含义：下一次着地（75 步内）优先，否则正在接触的落点，否则无。
2. 三项"指令版接触项"从第一阶段到第三阶段形式、权重都不变；第二阶段只把目标来源从参考指令换成规划器。退火只去掉必须有参考才能算的项。
3. 策略对规划器的短暂抖动不敏感，奖励也不因抖动误判。

## 2. 已确认的决定

| 编号 | 内容 | 决定 |
|---|---|---|
| D1 | 碎片合并、短接触过滤 | 都维持现状：数据集 `contact_flag` 原样；事后标签保留"短于 10 步的段丢弃" |
| D2 | 持续接触；接触标志位 | 下一次着地优先，否则当前落点；观测不加 9 维接触标志位 |
| D3 | 窗口 | 75 步（1.5 s） |
| D4 | 足迹和规划器扫描 | x ∈ [−0.4, 1.2]、y ∈ [−0.5, 0.5]，17 × 11，与跟踪器同一扫描（`PI_SCANNER`） |
| D5 | 第一阶段数据保留分区 | 不加 |
| D6 | 指令扰动（只作用于观测） | 每部位每步：1% 触发目标消失，0.5% 触发假目标；每次持续 1–3 步 |
| D7 | 第一阶段 | 从头训 50000 轮；启动时停掉 2 号卡上旧定义的 ACP-Restruct-G1-s1-50k |
| D8 | 迟滞、记忆 | 关闭：概率 < 0.4，或连续 3 步 < 0.5；打开：> 0.5。最近有效目标记忆 10 步 |
| D9 | 标签项"附近"半径 | 0.1 m（到连杆碰撞表面） |
| D10 | 资源 | 第一阶段 1 张卡，第二阶段 2 张卡，合计不超过 3 张，都在 5090D-17 |
| R1 | 接触奖励 | 采用对齐方案（指令版三项） |
| R2 | `commanded_contact_label` 权重 | 2.5，三个阶段相同 |
| R3 | 第一阶段原来的 `track_contact_target`、`contact_target_dist` | 删去，由指令版三项取代；`track_planned_contact` 也并入 |

## 3. 接触目标的定义（第一阶段指令、事后标签共用）

对每个部位 b、每一步 t（目标点在骨盆朝向坐标系下）：

- (a) 窗口 75 步内有下一次着地，且着地点在足迹框内 → 有效，目标 = 该着地点（现有规则）。
- (b) **持续接触兜底（新）**：不满足 (a)，t 时刻部位正处在一段接触中，且这段接触的着地点在足迹框内 → 有效，目标 = 这段接触的着地点。
- (c) 否则无效，目标为 0。

足迹框：x ∈ [−0.4, 1.2]，y ∈ [−0.5, 0.5]（不对称区间，替代现在的 `|x| ≤ 0.8`）。

接触段：数据集用 `contact_flag` 原样；事后标签用机器人竖直力 > 1 N（或世界模型接触头），丢弃短于 10 步的段，着地点取该段第一步的部位位置。

## 4. 奖励

### 4.1 完整权重表

| 组 | 项 | 第一阶段 | 第二阶段（η = η_rew） | 第三阶段目标回合 | 第三阶段参考回合 |
|---|---|---|---|---|---|
| 跟踪参考动作 | `track_base_pos` | 3.0 | 3.0 | 0 | 3.0 |
| | `track_base_vel` | 1.0 | 1.0 | 0 | 1.0 |
| | `track_joint_pos`（per_joint, σ 0.25） | 2.5 | 2.5 | 0 | 2.5 |
| | `track_joint_vel` | 0.5 | 0.5 | 0 | 0.5 |
| | `track_body_ori` / `_lin_vel` / `_ang_vel` | 各 1.0 | 各 1.0 | 0 | 各 1.0 |
| 只能用参考的接触项 | `track_contact_label` | 5.0 | 5.0·(1−η) | 0 | 0 |
| | `track_contact_pos_base` | 2.0 | 2.0·(1−η) | 0 | 0 |
| | `track_contact_pos_global` | 1.0 | 1.0·(1−η) | 0 | 0 |
| | `track_body_pos_anchor` | 1.0 | 1.0·(1−η) | 0 | 0 |
| **指令版接触项** | `commanded_contact_label`（新） | 2.5 | 2.5 | 2.5 | 2.5 |
| | `track_commanded_contact`（取代 `track_contact_target` 和 `track_planned_contact`） | 1.5 | 1.5 | 1.5 | 1.5 |
| | `commanded_contact_dist`（取代 `contact_target_dist`） | −2.0 | −2.0 | −2.0 | −2.0 |
| 正则 | `action_rate` −0.1、`action_rate_2nd` −0.05、`joint_torque` −1e-5、`torque_limits` −0.001、`dof_pos_limits` −10、`dof_vel_limits` −1、`contact_acc` −0.01 | 不变 | 不变 | 不变 | 不变 |
| 第三阶段目标项 | `move2goal` 等 | — | — | 不变 | — |

接触相关权重：第一阶段正向 5 + 2 + 1 + 1 + 2.5 + 1.5 = 13.0、负向 −2；第二阶段退火后和第三阶段正向 4.0、负向 −2。退火去掉的只有"必须有参考"的 9.0。

### 4.2 指令版三项的目标来源

| 阶段 | 目标 |
|---|---|
| 第一阶段 | 参考指令目标（第 3 节定义，真实骨盆位姿，**不带**指令扰动） |
| 第二阶段 | 两套各算一遍，按权重混合：`(1 − η_rew) · 项(参考指令目标) + η_rew · 项(规划器目标)` |
| 第三阶段 | 规划器目标 |

第二阶段采用确定性混合，不按概率抽样：两套目标各有自己的冻结状态，按概率切换会让冻结状态前后不一致。期望值和按概率选相同，没有抽样噪声。

### 4.3 共用状态：冻结目标 + 最近有效目标记忆

每套目标（参考、规划器）、每个部位维护：冻结目标 `(cbar, mbar)`（已有），最近有效目标 `last_w` 和它的年龄 `last_age`（新）。每一步：

1. 这一步目标有效：`last_w` = 这一步的目标，`last_age` = 0；否则 `last_age += 1`。
2. 部位悬空（κ < 0.5）：
   - 这一步目标有效 → 冻结目标 = 这一步的目标；
   - 这一步无效但 `last_age ≤ 10` → 冻结目标 = `last_w`，标为有效；
   - 否则冻结目标无效。
3. 部位接触（κ ≥ 0.5）：冻结目标保持不变。

κ：环境里是实测接触标志；想象展开里是世界模型接触头的概率（作开关时 detach）。
规划器目标一套用迟滞后的输出（第 5.5 节）。参考目标一套不会闪烁，记忆实际不起作用，为了代码统一照样维护。
回合结束、注入扰动时清零（与现在的 `frz_w` / `frz_m` 相同）。真实回合由 runner 维护，存进回放作为想象起点，在想象中按同样规则推进。

### 4.4 三项的定义

记号：对部位 b，"当前目标" `c_b`（这一步的目标，规划器一套经迟滞）和有效标志 `m_b`；冻结目标 `cbar_b`、`mbar_b`；d(x) = 点 x 到连杆 b 碰撞表面的距离（`LinkSurface.distance_local`）；κ_b 是接触。

1. **`commanded_contact_label`（2.5）**：每个部位
   - κ_b × (+1)：`mbar_b` 且 d(cbar_b) ≤ 0.1，且 `m_b` 且 |c_b − cbar_b| ≤ 0.1（指令当前仍指向这里）；
   - κ_b × 0：`mbar_b` 且 d(cbar_b) ≤ 0.1，但指令已指向别处；
   - κ_b × (−1)：其他情况（没有有效冻结目标，或离它 > 0.1 m）。

   9 个部位取平均。κ 作乘子时保留梯度（与 `track_contact_label` 相同）。
2. **`track_commanded_contact`（1.5）**：现有 `planned_contact_reward` 的 surface 形式，σ 0.2。悬空的部位（权重 (1−κ_b)·m_b）拉向 c_b，接触中的部位（权重 κ_b·mbar_b）拉向 cbar_b：`1 − Σ_b w_b (1 − exp(−d_b²/σ²)) / max(1, Σ_b w_b)`。所有有效目标都参与（最多提前 1.5 s），不再有 0.25 s 截断。
3. **`commanded_contact_dist`（−2.0）**：`Σ_b w_b · min(d_b, 0.5) / max(1, Σ_b w_b)`，w_b、d_b 与第 2 项相同。

### 4.5 各项作用（摘要）

| 项 | 作用 |
|---|---|
| 跟踪参考动作 7 项 | 动作的姿态、节奏；第二阶段"什么时候松开"主要靠它们 |
| `track_contact_label` | 接触时间跟参考（参考已松开而还贴着 −1）；第一阶段的松开信号 |
| `track_contact_pos_base` / `_global` | 接触连杆位置跟参考 |
| `track_body_pos_anchor` | 整体动作形状 |
| `commanded_contact_label` | 在指令指的地方接触 +1；指令移走后贴着不给分；没有计划的接触 −1 |
| `track_commanded_contact` | 把部位拉到指令落点（核，近处精确） |
| `commanded_contact_dist` | 远处也有梯度的距离惩罚，覆盖整个摆动过程 |
| 正则 | 平滑、限位 |

## 5. 观测和规划器

1. **第一阶段指令**按第 3 节生成；观测里加**指令扰动**（D6）。
   - 消失：有效目标置 0；
   - 假目标：在无效部位填入该部位最近一次有效目标（没有则取随机一个扫描点）。
   - 环境的 `contact_targets` 观测项、runner 想象展开的 `noisy_targets` 都要加，参数相同。奖励不受扰动影响。
2. **规划器扫描**改读 `PI_SCANNER`（x ∈ [−0.4, 1.2]，17 × 11）：环境 `planner` 观测组、runner 的 `mdp.planner_points` 和想象展开。网络结构不变。
3. **事后标签**按第 3 节（含持续接触兜底、新足迹框）。
4. **预训练**：用新第一阶段的成功回合（`scripts/acp/pretrain_planner.py`），不加权，门槛 0.5。不加保留分区。第二阶段每轮更新 1 次。
5. **解码迟滞**（D8）：每个环境、每个部位记"是否打开"和"连续低于 0.5 的步数"。
   - 打开期间，目标点仍每步取注意力最大的点；
   - 作用于策略观测和规划器一套奖励目标；
   - 状态存进回放，在想象中推进；
   - 规划器训练和离线评测的标签比对仍用逐步解码，评测另外报告带迟滞的结果。

## 6. 代码改动

所有新行为用开关控制，默认关闭，旧 run 可原样复现。新 run 一起打开：

| 开关 | 作用 |
|---|---|
| `ACP_CONTACT_HOLD=1` | 持续接触兜底（指令表格 + 事后标签） |
| `ACP_FOOTPRINT=wide` | 足迹框 x ∈ [−0.4, 1.2]（指令、`ACPMDP.targets`、事后标签） |
| `ACP_PLANNER_SCAN=wide` | 规划器扫描改读 `PI_SCANNER` |
| `ACP_CMD_PERTURB=1` | 指令扰动（观测） |
| `ACP_CONTACT_TERMS=commanded` | 指令版三项取代 `track_contact_target` / `contact_target_dist` / `track_planned_contact`；第二阶段按 4.2 混合 |
| `ACP_PLANNER_HYST=1` | 解码迟滞 |
| `ACP_FROZEN_MEMORY=10` | 最近有效目标记忆步数（0 = 关） |

逐文件：

1. **`tasks/acp/mdp/commands.py`**
   - `AcpReferenceContactsCfg`：足迹改成区间 `footprint_x=(lo, hi)`、`footprint_y=(lo, hi)`（标量按对称区间兼容旧配置）；加 `hold_fallback`、扰动参数。
   - `_build_tables`：用 `age` 求本段着地帧（t − age + 1），生成持续接触目标；`table_valid` / `table_pos_w` 按 (a) → (b) 合成。
   - `targets()`：新足迹测试。`command`（观测）加扰动；`targets(estimated=False)` 不加。
   - 新方法 `commanded_targets_w()`：给奖励用的世界坐标目标和有效标志（真实位姿、无扰动）。
2. **`rl/acp/motion.py`**：读区间足迹；其余共用表格。
3. **`rl/acp/mdp.py`**
   - `targets()` 新足迹；`noisy_targets()` 加扰动；`planner_points()` 用 wide 偏移。
   - `freeze_targets()` 扩展为带 `last_w` / `last_age` 的版本（`memory` 参数，0 = 现行为）。
   - 新函数 `commanded_contact_terms(bp, bR, targets, mask, frozen, kappa, surface, sigma, radius, clip)`，一次返回三项的值，环境、runner 的真实转移同步、想象展开共用。
   - `reward()`：在 `ACP_CONTACT_TERMS=commanded` 下，按 4.2 计算三项（第一阶段只算参考一套）；删去三个旧项。`weights()`：三项固定权重，四个参考接触项 × (1 − η_rew)。
   - `planned_targets()`：同时推进两套冻结状态和规划器迟滞状态。
4. **`rl/acp/planner.py`**：`decode_hysteresis(out, points, state, occ_on=0.5, occ_off=0.4, k=3)` → 目标、有效标志、新状态。
5. **`rl/acp/runner.py`**
   - `plan_contacts`、`_plan`、`planner_targets_world`：用迟滞解码。真实回合维护规划器迟滞状态。
   - 两套冻结状态（`frz_ref_*`、`frz_*`，各含 `last_w` / `last_age`），存进回放 `start_keys`，回合结束、注入时清零。
   - `sync_env_reward`：真实转移上按 4.2 重算三项，取代环境里的同名项（和现在重算 `track_planned_contact` 的做法相同）。
   - 第一阶段（`contact_source=reference`）也维护参考一套冻结状态，并取消现在"surface 形式需要 force_head"之外的额外限制检查。
6. **`rl/acp/hindsight.py`**：`label_episode(..., hold_fallback, footprint=((x0, x1), (y0, y1)))`；**`rl/acp/stage2.py`** 的 `add_episodes` 按开关传参。
7. **`rl/acp/stage3_mdp.py`**、**`rl/acp/stage3_runner.py`**：三项在目标回合和参考回合都启用，目标为规划器；`REF_ONLY_TERMS` 去掉旧项名、不含新三项；想象展开带迟滞和记忆。
8. **`tasks/acp/mdp/rewards.py`**、**`acp_env_cfg.py`**、**`observations.py`**
   - 环境侧三项：用参考指令目标和环境里的冻结状态，供第一阶段日志和环境评测，与 runner 用同一函数。
   - 开关打开时不注册 `track_contact_target` / `contact_target_dist` / `track_planned_contact`。
   - `planner` 观测组改读 `PI_SCANNER`；`contact_targets` 观测项加扰动。
9. **`scripts/acp/check_stage3.py`**：对拍改成新三项（带两套冻结状态）。**`scripts/acp/pretrain_planner.py`**：跟随开关，无需单独改。评测脚本加"带迟滞"的报告。

## 7. 实现顺序（每步一个提交，提交后立刻推送）

| 步 | 内容 | 验证 |
|---|---|---|
| P1 | 接触目标定义：`commands.py` 持续接触兜底 + 区间足迹，`motion.py`、`mdp.targets` | 离线统计 v7 新旧指令表格：只有"接触中且窗口内无下一次着地"的步变化；(a) 成立的步逐一相等；新框下身后丢弃的比例 |
| P2 | 事后标签：`hindsight.py`、`stage2.py` | 用误报分析里存的第一阶段回合比较新旧标签 |
| P3 | 规划器扫描 wide | 环境 `planner` 组与 runner `planner_points` 逐点相等 |
| P4 | 指令扰动 | 统计扰动频率和时长符合 D6；奖励不受影响 |
| P5 | 冻结状态 + 记忆（`freeze_targets` 扩展）、`commanded_contact_terms`、`reward` / `weights`、环境侧三项、runner 同步和回放键 | 单元测试（第 6 节表的四种情况 + 4.4 每个分支）；环境值与 runner 同步值逐步相等；想象展开把世界模型接触换成实测标志时，与真实回合逐步相等 |
| P6 | 迟滞解码（`planner.py`、runner、想象展开） | 单元测试：概率序列 → 打开/关闭序列 |
| P7 | 第三阶段（`stage3_mdp`、`stage3_runner`、`check_stage3`） | `check_stage3` 全部通过 |
| P8 | 冒烟测试：第一、二、三阶段各 20 轮（debug 模式） | 无报错；各奖励分项有值且量级合理；回放新键正确 |

## 8. 训练和评测

| 步骤 | 内容 | 卡 | 预计时长 |
|---|---|---|---|
实际安排（12-10 00:40 起，5090D-17，worktree `InstinctMJ-ACP-PlanB-G1` @bf531eb，脚本 `/data/miku/work/planb_{common,lineA,lineB,lineD,evalC}.sh`，日志 `runs/instinctmj/pipelines/PlanB-G1/pipeline.log`）：

| 线 | 卡 | 内容 |
|---|---|---|
| A（s50） | GPU0 | 第一阶段从头训 50000 轮（`rp1AcpTrackV1_PlanB-G1`）→ 用 model_50000 收集 + 预训练规划器 → 第二阶段 10000 轮 → 第三阶段 10000 轮 |
| B（s30） | GPU1 | 等 A 线第一阶段 model_30000 → 收集 + 预训练规划器（`planner_s30.pt`）→ 第二阶段 10000 轮 → 第三阶段 10000 轮 |
| D（s30-nohyst，对照） | GPU3（第 4 张卡，用户 12-10 同意） | B 线第二阶段开始时，用同一个 model_30000 和同一个 `planner_s30.pt`，第二阶段 10000 轮，**关掉迟滞和冻结目标记忆**（`ACP_PLANNER_HYST=0 ACP_FROZEN_MEMORY=0`），检验抖动对策 |
| C（评测） | GPU2 | 模型存出即评：第一阶段 30000 / 50000 轮、两条线的第二阶段 10000 轮（eval_tracker robust）、第三阶段 10000 轮（eval_goal paper + eval_tracker）；D 线第二阶段完成后补评 |

A 线对 B 线：第一阶段 30000 轮还是 50000 轮更好。B 线对 D 线：迟滞和记忆是否有用。

第二阶段每 1000 轮记录：按地形成功率、各奖励分项、每个部位的平均接触时长与第一阶段之比（发现"粘着不放"）、规划器按地形的召回率和误报率。

**判断标准（第二阶段 10000 轮）**：
- 攀爬成功率不低于旧 run（34/104），梯子不低于 PlannerPretrain C（27/56）；
- 梯子、攀爬上手的召回率退火后不低于 0.5；
- 攀爬的膝盖接触不归零；
- 各部位平均接触时长不超过第一阶段的 1.5 倍。

**收尾**：HISTORY 记录（含固定提交号）、删 PlannerPretrain worktree、`mds check`。

## 9. 风险

1. **第一阶段奖励变了**：多了标签项 2.5，跟踪项不再截断在 0.25 s，距离项改成表面形式。ACP-Restruct-G1 不是严格的对照；梯子成功率若明显下降，先考虑给距离项加回按时间截断（只对参考一套）。
2. **跟踪项不截断后**，远处目标会拉低平均值、稀释近处目标的梯度；靠距离项补远处梯度。若落点精度下降，改为按距离加权。
3. **"该松开"在退火后只剩"不给分"**，可能粘着不放：第二阶段监测接触时长。
4. **足迹前移**，身后 0.4–0.8 m 不再有目标：P1 统计身后丢弃比例，明显时再讨论扩到 [−0.8, 1.2]。
5. **两套冻结状态和迟滞状态都进回放**：回放每步多约 2 × 9 × 5 个数，显存增加很少；想象推进的正确性由 P5 的逐步对拍保证。
