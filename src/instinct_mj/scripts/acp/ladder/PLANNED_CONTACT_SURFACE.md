# `track_planned_contact` 改造方案：现状、问题、改法和依据

2026-12-01。背景是 `track_contact_target` 三种目标模式的消融（`CONTACT_TARGET_REWARD.md`；消融报告在本地 `videos/ctt_ablation/REPORT.md`，不在仓库里，下文的"REPORT x 节"指它）。

结论先说：
- Stage 2/3 里负责"手脚落到 planner 给的接触点"的 `track_planned_contact`，现在的形式几乎是常数，没起作用；
- 直接把 Stage 1 的 surface 形式搬过来也不行：目标的含义不同，会把站着的脚、握杆的手提前拉走；
- 打算改成"接触时冻结落点、离开接触时追下一个落点"的 surface 形式。

---

## 1. 现在是怎么做的

### 1.1 这一项在做什么

Stage 2 起，planner 根据高度图和本体状态，为 9 个接触部位（左右膝、骨盆、左右踝、左右肘、左右腕）各预测一个"接下来要接触的地形点"，同时给出这个点有没有效。
`track_planned_contact` 奖励部位落到这些点上。

### 1.2 公式

$$r = \exp\Big(-\frac{\sum_b m_b\,|p_b - c_b|^2}{\sigma^2 \max(1, \sum_b m_b)}\Big),\quad \sigma = 1\text{ m}$$

- $p_b$：部位 link 的**原点**（手腕关节中心、踝关节中心……），在真实骨盆的 yaw 坐标系里；
- $c_b$：目标点（地形上的接触点）；
- $m_b$：这个部位有没有有效目标。

### 1.3 目标点是什么

两种来源，含义相同，都是**严格在当前时刻之后、1.5 s 以内的下一次接触开始的位置**（`commands.py` `_build_tables`：`next_onset` = 大于 t 的最小接触开始帧，`valid` = 在 `lookahead_s` 1.5 s 以内）：

| 用在哪 | 目标来源 |
|---|---|
| Stage 1，以及 env 端的计算 | 参考动作标注的接触表（`ref_target_pos_w`） |
| Stage 2/3 的想象端和 reward 同步 | planner 的输出（`AttentionContactPlanner.decode`：只有位置和有效与否，**没有时间**） |

所以一只正站在地上的脚，它的"目标"是它**下一步**的落点；一只握着横杆的手，目标是**下一根**横杆。

### 1.4 各阶段的权重

| 阶段 | 权重 | 说明 |
|---|---|---|
| Stage 1 | 0 | 只作诊断 |
| Stage 2 | 1.5 × η_rew（第 3000→7000 iter 从 0 升到 1） | 同时参考接触类的几项按 (1 − η_rew) 淡出（`mdp.py` `weights`） |
| Stage 3 | 1.5 | 参考接触类几项权重为 0（`acp_stage3_env_cfg.py` `make_stage3_rewards`） |

### 1.5 代码里算在哪

三处，公式必须一致：

| 位置 | 作用 |
|---|---|
| `rl/acp/mdp.py` `ACPMDP.reward` | 想象里的 reward，policy 实际是对它做 BPTT 训练的；Stage 3 的 `reward_mixed` 也调用它 |
| `rl/acp/runner.py` `sync_env_reward` | 真实转移的 reward 换成想象同一个目标（用 planner 的目标），存进回放、给 reset bins |
| `tasks/acp/mdp/rewards.py` `track_planned_contact` | env 端（参考目标）；Stage 3 用 `goal.py` 的 `_ref_only` 包一层，只给跟参考的 env |

---

## 2. 有什么问题

### 2.1 问题一：基本是常数，几乎没有梯度

σ = 1 m 太宽。例子：两只脚踩在地上，一只手要去够横杆（link 原点到接触点的固有偏差：脚按 8 cm、手按 20 cm 算，见 2.2）：

| 情况 | 现在的值 | surface 形式（σ 0.2，每个部位单独 exp） |
|---|---|---|
| 手正确碰到横杆 | 0.983 | 1.00 |
| 手偏 15 cm | 0.956 | 0.86 |
| 手偏 30 cm | 0.916 | 0.70 |
| "正确"和"偏 15 cm"的差（× 权重 1.5） | 0.04 | 0.21 |
| 手偏 15 cm 时对手位置的梯度（每米） | 约 0.22 | 约 1.4 |

### 2.2 问题二：误差量的是 link 原点，照着做也有固定偏差

接触点在地形表面，link 原点在部位内部。`CONTACT_TARGET_REWARD.md` 里量过参考数据：接触开始那一刻，link 原点到标注接触点的距离中位数是手 19.9 cm、脚 7.9–9.9 cm、膝 8.5 cm。
完全照参考做，这一项也不会是满分。所以 σ 不能收紧，一收紧就等于奖励"把腕部塞进横杆里"，这也是它一直用 σ = 1 m 的原因。

### 2.3 问题三：所有部位放进一个 exp

一个部位离目标远，整个 exp 变小，其他部位做得好坏都看不出来，梯度一起被压低。σ = 1 m 时不明显，一旦想收紧 σ 就会出现。

### 2.4 问题四：Stage 3 到达目标的 env 里，它是唯一管"手脚放哪"的信号

Stage 3 到达目标的 env 没有参考动作：
- `track_contact_label`、`_pos_base`、`_pos_global`、`track_contact_target` 权重都是 0；
- `track_body_pos_anchor` 随 (1 − η_rew) 淡出为 0；
- 目标项（`move2goal`、`standatgoal`）和风格项（`flat_orientation`、`slippage`、`stumbling`……）都不管落点；
- `stage3_mdp.reward_mixed` 只在有 planner 目标时把 `track_planned_contact` 留给到达目标的 env（`stage3_mdp.py` 207–211 行）。

所以在梅花桩、窄平台、梯子这些需要精确落点的地形上，落点信号只剩这一项，而它几乎是常数。

### 2.5 后果：Stage 1 的改进带不到 Stage 2/3

`track_contact_target`（Stage 1 的新项）在 Stage 2 随 (1 − η_rew) 淡出，接手的是这个旧形式的 `track_planned_contact`，三组完全相同。

---

## 3. 依据（数据）

| # | 依据 | 来源 |
|---|---|---|
| 1 | Stage 2 末、Stage 3 全程，`track_planned_contact`（加权）稳定在 1.41–1.43 / 1.5，即每步约 0.94–0.95，三组之间相差 < 0.01 | TensorBoard `imagination/reward_term/track_planned_contact`，最后 500 iter 平均（REPORT 4.2 节） |
| 2 | link 原点到接触点的固有偏差：手 19.9 cm、脚 7.9–9.9 cm、膝 8.5 cm（中位数）；重置到参考姿态时，surface 距离：手 0 cm、脚 0.5 cm、膝 1.1 cm | `scripts/acp/ladder/CONTACT_TARGET_REWARD.md` |
| 3 | Stage 1 消融里 surface 最好：paper 0.818 vs link 0.784 / point 0.775；爬梯 0.40 vs 0.21 / 0.30，parkour 0.77 vs 0.52 / 0.65 | Stage 1 全数据集评测（REPORT 3.3 节） |
| 4 | Stage 2 末三组被拉平：提前终止比例 0.628 / 0.637 / 0.628，爬梯 0.913 / 0.910 / 0.901 | TensorBoard（REPORT 4.3 节） |
| 5 | Stage 3 踩点类地形主要靠摔倒结束：double_stones 摔倒 74–83 %、discrete_platforms 58–68 %、pallets 与 beam 约 55 %；梯子 0–4 % | Stage 3 评测（eval_goal，paper，REPORT 5.2 节） |
| 6 | Stage 3 里到达目标的 env 只有 `track_planned_contact` 管落点 | `acp_stage3_env_cfg.py` `make_stage3_rewards`、`stage3_mdp.py` `reward_mixed`、`mdp.py` `weights` |
| 7 | 直接搬 surface 形式的冒烟测试结果（见第 4 节） | 第一版的检查脚本（没有提交），5090D-3 GPU 7，512 env |

说明：
- 第 1、2 条直接说明"现在不起作用"。
- 第 3、4 条说明"Stage 1 有效的东西被 Stage 2 换掉了"。
- 第 5、6 条说明 Stage 3 的薄弱地形正好缺落点信号。
- 第 5 条只是相关，不能证明 Stage 3 摔倒就是这个原因造成的。改完以后要用实验验证。

---

## 4. 第一版改法为什么不行（已经试过）

最初的方案：直接用 Stage 1 surface 的形式。误差 = 目标点到部位碰撞体表面的距离，每个部位单独 exp，σ 0.2 m：

$$r = 1 - \frac{\sum_b m_b\,(1 - e^{-d_b^2/\sigma^2})}{\max(1, \sum_b m_b)}$$

代码已经写好（`5090D-3:/data/miku/work/InstinctMJ-ptc`，`ACP_PLANNED_CONTACT=surface` 开关，默认旧形式），**没有提交**。冒烟测试：Track 任务、v11、512 个 env、关掉随机化，重置到参考状态后零动作走 40 步。

- 正确性没问题：env 端和想象端公式的值最大差 1.4e-5，目标表、有效掩码完全相同；旧形式重写后数值不变（最大差 1.3e-5）。
- **问题**：机器人照参考动作做时，这一项平均只有 **0.37**（旧形式 0.80）。按部位统计，部位表面到它的目标（下一次接触）的距离：

| 部位 | 状态 | 样本数 | 中位数 | 90 % | < 20 cm | < 30 cm |
|---|---|---|---|---|---|---|
| 脚 | 正在接触（支撑） | 13947 | 45 cm | 74 cm | 11 % | 21 % |
| 脚 | 未接触（摆动） | 8576 | 34 cm | 71 cm | 27 % | 43 % |
| 手 | 正在接触（握杆） | 1622 | 42 cm | 94 cm | 27 % | 37 % |
| 膝 | 未接触 | 2585 | 32 cm | 52 cm | 27 % | 47 % |

原因是 1.3 节：目标是"下一次接触"，最远在 1.5 s 以后。结果有两个：
1. **做对了也被扣分**：照参考做只有 0.37。
2. **提前拉走正在接触的部位**：支撑脚有 21 %、握杆的手有 37 % 的时间离下一个目标不到 30 cm，正好是 σ = 0.2 m 拉力最强的距离。等于催支撑脚提前迈步、催握杆的手提前松开去够下一根。

Stage 1 的 `track_contact_target` 没有这个问题，因为它的目标定义不同：接触期间是**当前接触**的位置，接触前只看 0.25 s 以内的下一次接触。
planner 只输出位置、不输出时间，这个时间窗没法搬过来。

---

## 5. 打算怎么改：接触时冻结落点

### 5.1 规则

对每个部位 b，每一步：

| 部位状态 | 目标 | 误差 |
|---|---|---|
| 没接触 | planner 当前给的点 $c_b$（下一个落点） | $d_b$ = $c_b$ 到部位碰撞体表面的距离 |
| 正在接触 | **冻结点** $\bar c_b$ = 落地前最后一步的 $c_b$ | $\bar d_b$ = $\bar c_b$ 到部位碰撞体表面的距离 |
| 离开接触 | 冻结点作废，回到追 planner 的下一个点 | |

$$r = 1 - \frac{\sum_b \big[(1-\kappa_b)\,m_b\,(1 - e^{-d_b^2/\sigma^2}) + \kappa_b\,\bar m_b\,(1 - e^{-\bar d_b^2/\sigma^2})\big]}{\max\big(1, \sum_b [(1-\kappa_b) m_b + \kappa_b \bar m_b]\big)},\quad \sigma = 0.2\text{ m}$$

- $\kappa_b \in [0,1]$：部位 b 是否接触（见 5.2），**截断梯度**；
- $m_b$：planner 目标是否有效；$\bar m_b$：冻结点是否有效；
- 冻结点的更新：$\kappa_b < 0.5$ 时，$\bar c_b \leftarrow c_b$、$\bar m_b \leftarrow m_b$（没接触时一直跟着当前目标）；$\kappa_b \ge 0.5$ 时保持不变。这样落地那一刻自动冻结在"落地前最后一步的目标"上。

### 5.2 "是否接触"用什么

都是现成的量，世界模型不用改：

| 地方 | 用的量 | 说明 |
|---|---|---|
| 想象端 | 世界模型接触头的预测 `sigmoid(logits)` | 已经作为 `contact` 参数传进 `mdp.reward`，`track_contact_label`、`slippage` 在用；接触头用真实接触做 BCE 训练（`wm/contact_bce`） |
| env 端 | 接触传感器测到的接触 | 就是接触头的训练标签 |
| 同步端 | 采集时读出的同一个测量接触 | 已经存进回放的 `contact` 字段 |

**为什么截断梯度**：接触头对状态、对动作可微。如果不截断，"接触概率高 → 用冻结点、不追新目标"会给 policy 一个梯度，让它去操纵接触头的预测，而不是真的把部位放到位。
截断后，接触概率只当开关用，梯度只经过"部位表面到目标点的距离"，也就是由运动学算出来的部位位置。

### 5.3 每个部位要多记的状态

冻结点 $\bar c_b$（世界坐标，9×3）和 $\bar m_b$（9 个布尔量）：

| 地方 | 怎么维护 |
|---|---|
| 想象端 | 32 步 rollout 里逐步更新；起始值从真实采集时记下的值取（存进回放），没有时取"无冻结点" |
| env 端 | reward 项改成带状态的类（`ManagerTermBase`），episode 重置时清空 |
| 同步端 | runner 每个 env 维护一份，episode 结束时清空 |

### 5.4 不变的部分

- planner 本身、它预测什么，都不变；
- 权重 1.5、Stage 2 的 η 调度不变；
- 默认仍是旧形式，用环境变量 `ACP_PLANNED_CONTACT=surface` 打开，旧 checkpoint、旧实验都不受影响；
- Stage 1 里这一项权重为 0，所以现有的 Stage 1 checkpoint 可以直接接着跑 Stage 2/3。

---

## 6. 改完有什么好处（预期，要实验验证）

1. **照参考做时，接触中的部位基本不扣分**：落在计划点上，冻结点的误差接近 0。实测见第 10 节：中位数 0.968，第一版只有 0.497。
   摆动中、离落点还远的部位仍然扣分，旧形式也一样，所以均值不是 1（0.843，旧形式 0.861）。
2. **不再提前拉走支撑脚和握杆的手**：接触期间只看自己的落点，不看下一个目标。
3. **落错地方会一直被扣分**：冻结点让"落地后偏离计划点"持续扣分，没有"随便落地就不扣分"的漏洞。简单门控（接触就不扣分）有这个漏洞。
4. **拉力强得多**：离目标 15 cm 时梯度约是现在的 6 倍（2.1 节）。
5. **一个部位偏远不影响其他部位**：每个部位单独 exp。
6. **Stage 1 的 surface 改进能延续到 Stage 2/3**；Stage 3 到达目标的 env 第一次有了有效的落点信号，预期对梅花桩、窄平台、梯子最有用。

---

## 7. 风险

| 风险 | 说明 | 应对 |
|---|---|---|
| planner 给错点 | Stage 2 末 top1_err 约 0.18；σ 收紧后，错的点也会被用力拉过去 | 监控 top1_err；必要时 σ 用 0.3 m，或在 Stage 2 里随 η_rew 从 1 m 收紧到 0.2 m |
| 接触判断有误 | 接触头会错判；错判会让部位错用冻结点或者错追新目标 | 截断梯度，只当开关；看 `wm/contact_bce`；必要时改用地形 SDF 算的几何接触 |
| 落地前 planner 的点在跳 | 摆动中目标可能在候选点之间切换，冻结时刚好跳到一个错的点 | 冒烟测试里统计冻结点和实际落点的距离 |
| 站着不动不扣分 | 接触期间按冻结点算，站在原地就是满分；Stage 1 的 `track_contact_target` 也是这样 | 由 `move2goal` 等目标项推动前进；评测里看 t_reach 和超时比例 |
| 想象端多了一个状态 | 32 步 rollout 和回放要多带一个 9×3 的量 | 一致性测试覆盖 |
| 梯子仍然握不住 | Stage 3 到达目标的 env 没有腕部吸附（`acp_stage3_cfg.py` `grasp` 的注释）；这项改动只能把手拉到横杆上 | 抓握要另外改 |

---

## 8. 验证计划

1. **一致性**：env 端、同步端、想象端在相同状态下数值相同（< 1e-4），冻结点的更新逻辑相同。
2. **照参考做的分数**：同样的设置（零动作、40 步、512 env），预期均值接近 1；分部位统计冻结点到实际落点的距离。
3. **短训练**：从 ctt surface 的 Stage 2 checkpoint 起跑 Stage 3 20 个 iter，确认想象、同步、Stage 3 env 端三条路径都正常。
4. **对比实验**：从 surface 的 Stage 1 checkpoint（model_30000）重跑 Stage 2 + 3，旧形式和新形式各一组。看三样：
   - Stage 2 末用 eval_tracker 评跟踪的退步；
   - Stage 3 用 eval_goal 评 double_stones、discrete_platforms、pallets、beam 和梯子；
   - getup、vault 有没有变差。

   不用重跑 Stage 1，每组约 6 小时。

## 9. 实现

- 开关：`ACP_PLANNED_CONTACT=surface`（默认 `legacy`，即原来的形式），`ACP_PLANNED_CONTACT_SIGMA`（surface 默认 0.2）。构建配置时读取，记录在 run 的 `params/env.yaml` 里。
  Stage 1 里这一项权重为 0，只需要在 Stage 2、Stage 3 的进程里设置；用 `train_pipeline.sh` 时设一次即可，三个阶段都会继承。
- 公式：`rl/acp/mdp.py` 的 `planned_contact_reward`（三处共用）和 `freeze_targets`（冻结点更新一步）。
- 想象：`ACPMDP.planned_targets` 按时间顺序算出每一步的冻结点，接触用世界模型接触头的概率（截断梯度）。
  调用处是 Stage 2 的 `ACPRunner.policy_update`，以及 Stage 3 的 `_return_ref` 和 `_return_goal`。
- 采集与同步：runner 维护每个 env 的冻结点（`frz_w` / `frz_m`），在 `sync_env_reward` 里用测量接触推进，起始状态的冻结点存进回放（`start_keys`），作为想象的初值。
  episode 结束、参考注入（传送）时清空。
- env 端：`rewards.track_planned_contact` 把冻结点记在 command term 上，episode 长度不增长时（新 episode）清空。
- 限制：要求 `contact_detect='force_head'` 且 `geo_contact=False`，否则启动时报错。

## 10. 测试结果

5090D-3 GPU 7（空卡），v11，`ACP_GRASP=1`。脚本：1、2 是 `scripts/acp/check_planned_contact.py`，3 是 `scripts/acp/check_planned_contact_ref.py`
（`ACP_PLANNED_CONTACT=surface ACP_DATASET=<v11> python <脚本>`）。

1. **冻结语义**（CPU 单元测试）：接触序列"离地、接触、接触、离地、接触"，冻结点依次是第 1、1、1、4、4 步的目标。
   起始就在接触、没有初值时，没有冻结点；有初值时，保持初值。
2. **一致性**（512 个 env，40 步）：env 端的有状态函数和独立维护的冻结点加共用公式，冻结点逐元素相同，奖励值最大差 3e-5。
   旧形式重写后和原来一致（最大差 1.3e-5）。
3. **照参考做**（运动学回放：2048 个参考起点 × 120 步，跳过 30 步预热，部位位姿 = 参考，接触 = 参考标记，目标 = 参考的下一次接触）：

   | 形式 | 均值 | 中位数 | 10 % 分位 |
   |---|---|---|---|
   | 旧形式（σ 1 m） | 0.861 | 0.913 | 0.616 |
   | 第一版（无冻结） | 0.547 | 0.497 | 0.000 |
   | 冻结版 | 0.843 | 0.968 | 0.500 |

   冻结版里，接触中的部位到冻结点的距离（中位数 / 90 %）：脚 1.7 / 9.6 cm，膝 2.6 / 7.3 cm，手 2.4 / 10.1 cm，肘 4.8 / 20.4 cm；
   每个部位平均扣分 0.04–0.08（肘 0.18）。摆动中的部位离目标中位数约 22 cm，平均扣分约 0.58。
4. **Stage 3 短训练**：从 ctt surface 的 Stage 2 model_10000 起跑，1024 个 env，30 个 iter，`vfs_warmup_iters` 改为 5，跟参考和到达目标两条路径都有 policy 更新。没有报错。
   `track_planned_contact`（加权）：跟参考的 env 1.34 / 1.5，到达目标的 env 1.25 / 1.5（旧形式在 Stage 3 稳定在约 1.43）。
5. **默认路径**：不设环境变量，同样的 Stage 3 跑 10 个 iter，没有报错，配置里是 `form: legacy`、`sigma: 1.0`。

注意：零动作的 env 测试（机器人站着不动）不能用来衡量"照参考做"。那种情况下机器人不迈步，冻结点停在第一次读到的目标上；
而且刚重置的状态还没有接触读数。训练里 reward 都是在走过一步之后计算，不受影响。

## 2026-12-02：默认值改为开启

`ACP_CONTACT_TARGET` 默认 `surface`，`ACP_PLANNED_CONTACT` 默认 `surface`（σ 0.2），RP1 Stage 1 的 `ACP_EVAL_TERMS` 默认开。
要旧行为：`ACP_CONTACT_TARGET=link`、`ACP_PLANNED_CONTACT=legacy`、`ACP_EVAL_TERMS=0`。这之前启动、没设这些变量的 run 都是旧行为，评测或续训时要显式设上。

## 2026-12-02：修复 Stage 3 的冻结目标

冻结目标（`frz_w` / `frz_m`）原来只在 `ACPRunner.sync_env_reward` 里推进。Stage 3 没有 reset bins，不算 env reward，也就从不调用它，
所以 Stage 3 的 buffer 里冻结目标全是空的：想象 rollout 起点已经在接触中的身体（支撑脚、握着横档的手）没有落点目标，
直到它抬起再落下。现在 `collect` 每一步都用 planner 在 S1 的目标推进冻结目标（有 planner 的 Stage 2 / 3 都一样），
`sync_env_reward` 只读取；episode 结束或瞬移时清空（目标点也置零）。Stage 1 没有 planner，不受影响。
