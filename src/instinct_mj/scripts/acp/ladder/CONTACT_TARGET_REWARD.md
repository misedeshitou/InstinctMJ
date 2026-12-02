# `track_contact_target`：把接触部位拉到参考接触位置的 reward

2026-12-01 新增。背景分析见同目录的 `HAND_VS_FOOT_CONTACT.md`。

## 为什么加

爬梯评测（`rp1_acp_v8_grasp_s1` 的 `model_25000.pt`）里，手离参考位置约 15–20 cm 时，现有 reward 几乎没有把手拉到杆上的力：

- `track_contact_label` 只在部位快碰到时才有梯度（sigmoid 饱和）；
- 三个位置项（`track_contact_pos_base` / `_global`、`track_body_pos_anchor`）σ 太宽，或者 9–14 个部位平均后被稀释；
- 原有的 `track_planned_contact` 在 Stage 1 权重为 0、σ = 1 m，而且它的目标点本身有偏差（见下）。

想要的是一个**对所有部位、所有任务通用**的规则：只要参考里这个部位有接触，就有一个密集的力把它拉到接触位置。

## 改了什么（对应讨论里的 1–4）

没有原地修改 `track_planned_contact`：它在 Stage 2/3 里和 planner 绑定（`runner.sync_env_reward`、`stage3_mdp`、`goal.py`），
原地改会改变后两个阶段的行为。新加一项 `track_contact_target`：

| | `track_planned_contact`（原有，未改） | `track_contact_target`（新增） |
|---|---|---|
| 1. 目标点 | 地形上标注的接触点 `contact_pos_w` | **参考的 link 位置**（和机器人比的是同一个点） |
| 2. 什么时候有目标 | 1.5 s 内的下一次接触开始 | **接触期间**：当前帧的参考 link 位置；**接触前**：下一次接触开始那一帧的参考 link 位置，只在开始前 `link_target_approach_s`（0.25 s）内有效 |
| 3. 多个部位怎么合 | 误差平方和放进一个 exp：一个部位偏远，所有部位的梯度一起消失 | **每个部位各取 exp 再平均**：`1 − Σ m_b·(1 − exp(−e_b²/σ²)) / max(1, Σ m_b)` |
| 4. σ / 权重 | σ = 1.0 m；Stage 1 权重 0，Stage 2/3 为 1.5·η | **σ = 0.2 m，权重 1.5**；Stage 1 起作用，Stage 2 乘 (1 − η_rew) 淡出，Stage 3 为 0 |

没有目标的部位不参与；所有部位都没有目标时这一项为 1（只会因偏离而减少，不会因为"有接触"而多拿分）。
误差在世界坐标里算，等价于原有项在骨盆朝向坐标系里算（旋转不改变距离）。

### 第 1 条：为什么不用地形接触点

在参考数据里量了接触开始那一刻，link 原点到标注接触点的距离（`logs/eval` 里 25k 回放的参考轨迹）：

| 部位 | 中位数 | 90% |
|---|---|---|
| 手（腕部 link 原点 → 杆表面） | 19.9 cm | 20.8 cm |
| 脚（踝 link 原点 → 地面） | 7.9–9.9 cm | 10–14 cm |
| 膝 | 8.5 cm | 17 cm |

完全照参考做，这个误差也降不下来。σ = 0.2 m 时手会一直被扣分，等于奖励"把腕部塞进杆里"。
改成参考 link 位置后，照参考做误差为 0，不需要按部位单独修正。

### 第 2 条：为什么接触前只看 0.25 s

讨论时说的是"接触开始前用下一次接触"。实现时加了一个时间窗：下一次接触在 1.5 s 内都算的话，σ = 0.2 m 会在脚还在摆动、
离落点 0.5 m 远时就把它往落点拉，和参考轨迹冲突（脚会抢跑）。只在接触前 0.25 s 内给目标，这时参考的 link 已经接近落点，
拉力和轨迹一致。窗口是一个全局参数（`AcpReferenceContactsCfg.link_target_approach_s`），设成 1.5 就是讨论时的原始版本。

## 三种目标模式（消融，2026-12-01）

`ACP_CONTACT_TARGET`（只对当前进程生效，构建配置时读取，记录在 run 的 `params/env.yaml` 里 `track_contact_target.params.target`）：

| 模式 | 目标 | 误差 e_b |
|---|---|---|
| `link`（默认） | 参考的 link 位置 | link 原点到目标的距离 |
| `point` | 地形上标注的接触点（`contact_pos_w`），时间安排和掩码同上 | link 原点到接触点的距离 |
| `surface`（方案 A） | 同 `point` | 接触点到这个部位**碰撞体表面**的距离（`rl/acp/link_surface.py`，用 `body_spheres.segments` 的精确胶囊/球，RP1 的 9 个部位全是胶囊或球） |

`surface` 只需要接触点，所以 planner 给的目标（Stage 2/3）也能直接用这种误差；这次消融**没有**改 `track_planned_contact`。

检查（5090D-3，v11，`ACP_GRASP=1`，512 个 env，重置后零动作走 5 步）：三种模式下 env 端和想象端的目标表完全相同，reward 差 ≤ 2e-5。
重置到参考状态时，正在接触的部位误差（中位数 / 90%）：

| 模式 | 脚 | 膝 | 手 |
|---|---|---|---|
| link | 0 / 0 cm | 0 / 0 cm | 0 / 0 cm |
| point | 6.0 / 11.1 cm | 11.6 / 18.2 cm | 16.4 / 18.2 cm |
| surface | 0.5 / 1.4 cm | 1.1 / 3.7 cm | 0.0 / 1.0 cm |

`point` 模式下照参考做也有 6–16 cm 的误差，σ = 0.2 m 时会一直被扣分；`surface` 证实了标注的接触点就在部位表面上。

## 改动的文件

| 文件 | 改动 |
|---|---|
| `tasks/acp/mdp/commands.py` | `AcpReferenceContactsCfg.link_target_approach_s`；`_build_tables` 里为每条片段、每个 sidecar 帧预计算目标表 `table_link_target`（片段局部坐标）和 `table_link_target_valid`（`_link_targets`）；`link_targets()` 返回当前时刻的世界坐标目标和掩码 |
| `tasks/acp/mdp/rewards.py` | env 端的 `track_contact_target`（供 reset bins 和 Stage 2 的 reward 同步） |
| `tasks/acp/acp_env_cfg.py` | `make_rewards()` 加入这一项，权重 1.5，σ 0.2（G1 / RP1 的 Stage 1、2 共用） |
| `rl/acp/motion.py` | `ACPMotion` 读同一张目标表，`link_target(f, phase, target)` |
| `rl/acp/link_surface.py` | `surface` 模式：点到部位碰撞体表面的距离（env 端和想象端共用） |
| `rl/acp/mdp.py` | 想象里的同名项（policy 实际训练用的就是这个）；`weights()` 里和其他参考接触项一起乘 (1 − η_rew) |
| `tasks/acp/mdp/goal.py`、`acp_stage3_env_cfg.py`、`rl/acp/stage3_mdp.py` | Stage 3：只作用于跟参考的 env，权重 0（和另外三个参考接触项一样关掉） |

env 端和想象端读的是同一张预计算表，时间索引都用 `frame_index` / `table_index` 的同一套 floor 规则。

## 怎么关掉或调整

- 关掉：`make_rewards()` 里把 `track_contact_target` 的权重设成 0（或删掉这一项；想象端在没有这一项时会跳过）。
- σ：`params["sigma"]`；接触前的时间窗：`AcpReferenceContactsCfg.link_target_approach_s`。
- 旧的 run（2026-12-01 之前构建的任务）没有这一项，`weights()` 和 Stage 3 的掩码都做了存在性判断，加载旧 checkpoint 不受影响；
  网络输入维度没有变化，旧 checkpoint 可以直接续训（reward 变了，critic 的数值会重新适应）。

## 验证

2026-12-01 在 5090D-3 GPU 6 上做的冒烟测试（`ACP_GRASP=1`，v8 数据集，脚本在服务器 `~/InstinctMJ/logs/dbg_ctt/`）：

1. **env 端和想象端一致**（`check_ctt.py`，512 个 env，重置后零动作走 6 步）：
   - 两边的目标表逐元素相同（最大差 0），掩码相同；
   - env 端 reward 和按想象端公式（解析运动学的 link 位置）算出的值最大差 1.5e-5；
   - 仿真和解析运动学的 link 位置一致（差 0.00 cm）；
   - 接触期间的目标和当前参考 link 位置最大差 4.5–7.6 cm（取 512 个 env 中的最大值）。来源是 sidecar 帧和参考时间的取整方式不同，
     以及接触中的踝关节随脚掌滚动会移动，未逐项细分。
   - 在重置到参考状态时 reward 均值 0.93；零动作走 5 步后降到 0.87。
   - 有目标的部位：平均每个 env 约 2.1 个。按 sidecar 帧计，脚 37%、膝 2%、手 2%（手只在爬梯片段里有）、肘 1%、骨盆约 0。
2. **短训练能跑通**：`instinct-train Instinct-ACP-Track-RP1-v1 --num-envs 512 --agent.max-iterations 40 --agent.wm-only-iters 10`，
   40 次迭代（30 次有 policy 更新）无报错，TensorBoard 里有 `imagination/reward_term/track_contact_target`（加权后约 0.53，随机初始 policy）。

## 还没做的

- 没有用新 reward 训练过完整的 Stage 1，效果未知。建议用腕部吸附模式（`ACP_GRASP=1`）开一组对比，看：
  爬梯的握杆比例和爬到顶的比例；梅花桩、楼梯、parkour、平衡木有没有变差（σ = 0.2 m 也会收紧脚的约束）。
- 接触标签质量差的片段（参考和地形对不上）会被拉向错误的位置，需要靠评测发现。
- Stage 2/3 里接手的 `track_planned_contact` 仍是原来的形式（地形接触点、单个 exp、σ = 1 m），没有改。

## 2026-12-02：默认值改为开启

`ACP_CONTACT_TARGET` 默认 `surface`，`ACP_PLANNED_CONTACT` 默认 `surface`（σ 0.2），RP1 Stage 1 的 `ACP_EVAL_TERMS` 默认开。
要旧行为：`ACP_CONTACT_TARGET=link`、`ACP_PLANNED_CONTACT=legacy`、`ACP_EVAL_TERMS=0`。这之前启动、没设这些变量的 run 都是旧行为，评测或续训时要显式设上。
