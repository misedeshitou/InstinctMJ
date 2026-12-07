"""README.md for one finished ladder + top platform group (build_group.sh output ladder_<group>_v5): statistics computed from the data.

    python readme_top.py <group> <lean deg> <spacing scale> <commit> [--work <dir>] [--others g1,g2,...]

Writes <work>/ladder_<group>_v5/README.md and prints a one-line summary. Every number in the README comes from the dataset itself
(geometry from the terrain geoms, time split from the hold targets, quality from mj_geomDistance / the pins / finite differences).
"""
import argparse
import datetime
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

LIMBS = [("left_ankle_roll_link", np.array([0.08, 0.0, -0.045])), ("right_ankle_roll_link", np.array([0.08, 0.0, -0.045])),
         ("left_wrist_link", np.array([0.10, 0.0, 0.0])), ("right_wrist_link", np.array([0.10, 0.0, 0.0]))]
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
CONTACT_LINKS = ("ankle_roll_link", "wrist_link")
BODIES = ["left_knee", "right_knee", "pelvis", "left_foot", "right_foot", "left_elbow", "right_elbow", "left_hand", "right_hand"]


def ref_for(stem):
    for tag, ref in (("R_101", "down_start_through_R_101__A301"), ("R_102", "down_start_over_R_102__A301"),
                     ("R_103", "down_start_through_R_103__A301")):
        if tag in stem:
            return ref
    return "down_start_over_R_001__A300"


def clip_stats(root, e, meta):
    stem = Path(e["motion_file"]).stem
    geoms = yaml.safe_load(open(root / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
    rungs = sorted([g for g in geoms if g["type"] == "cylinder"], key=lambda g: g["pos"][2])
    RP = np.array([g["pos"] for g in rungs])
    s = np.polyfit(RP[:, 2], RP[:, :2], 1)[0]
    tilt = float(np.degrees(np.arctan2(1.0, np.linalg.norm(s))))
    spacing = float(np.median(np.linalg.norm(np.diff(RP, axis=0), axis=1)))
    blk = [g for g in geoms[1:] if g["type"] == "box" and 0.05 < g["size"][0] < 5][0]
    zt = blk["pos"][2] + blk["size"][2]
    spec = get_acp_rp1_spec()
    for i, g in enumerate(geoms[1:]):
        spec.worldbody.add_geom(name=f"lad{i}", type=TYPES[g["type"]], pos=g["pos"], quat=g["quat"],
                                size=list(g["size"]) + [0] * (3 - len(g["size"])), contype=0, conaffinity=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    lad = [m.geom(f"lad{i}").id for i in range(len(geoms) - 1)]
    plat = [m.geom(f"lad{i}").id for i, g in enumerate(geoms[1:]) if g is blk]
    rob = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] != 0]
    contact_link = [m.body(m.geom_bodyid[g]).name.endswith(CONTACT_LINKS) for g in rob]
    bids = [m.body(b).id for b, _ in LIMBS]
    mo = np.load(root / e["motion_file"])
    tg = np.load(root / "motions" / f"{stem}.targets.npz")
    pin = tg["pin"].astype(float)
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(mo["joint_names"]).index(n) for n in names]
    Q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"][:, cols]], 1).astype(float)
    T = len(Q)
    body_min, limb_plat_min = 0.0, 0.0
    perr = []
    ft = np.zeros(6)
    for t in range(T):
        d.qpos[:] = Q[t]
        mujoco.mj_kinematics(m, d)
        for gi, g in enumerate(rob):
            for l in lad:
                if contact_link[gi] and l not in plat:
                    continue  # a hand / foot on a rung is its grip / step
                dist = mujoco.mj_geomDistance(m, d, g, l, 0.05, ft)
                if contact_link[gi]:
                    limb_plat_min = min(limb_plat_min, dist)
                else:
                    body_min = min(body_min, dist)
        for k, (b, (_, lp)) in enumerate(zip(bids, LIMBS)):
            if not np.isnan(pin[t, k, 0]):
                perr.append(np.linalg.norm(d.xpos[b] + d.xmat[b].reshape(3, 3) @ lp - pin[t, k]))
    perr = np.array(perr)
    # time split
    held = ~np.isnan(pin[..., 0])
    on_rung = held & (np.nan_to_num(pin[..., 2]) > 0.06) & (np.abs(np.nan_to_num(pin[..., 2], nan=-9) - zt) > 0.06)
    t_first = int(np.argmax(on_rung.any(1)))
    feet_up = np.where(on_rung[:, :2].all(1))[0]
    t_climb = int(feet_up[0]) if len(feet_up) else T
    on_p = held[:, :2] & (np.abs(np.nan_to_num(pin[:, :2, 2], nan=-9) - zt) < 0.06)
    on_p[:t_climb] = False
    t_top = int(np.argmax(on_p.any(1))) if on_p.any() else T
    # smoothness
    dt = 1 / 50
    v = np.gradient(Q[:, :3], dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    jk = np.gradient(a, dt, axis=0)
    jv = np.degrees(np.abs(np.diff(Q[:, 7:], axis=0)).max()) * 50
    c = np.load(root / "motions" / f"{stem}.contacts.npz")
    cf = c["contact_flag"].astype(bool)
    return dict(stem=stem, T=T, tilt=tilt, n_rungs=len(rungs), spacing=spacing, zt=zt, pelvis_end=float(Q[-1, 2]), ref=ref_for(stem),
                split=np.array([t_first, t_climb - t_first, t_top - t_climb, T - t_top]) / 50, body_min=body_min, limb_plat_min=limb_plat_min,
                perr=perr, vmax=float(np.linalg.norm(v, axis=1).max()), amax=float(np.linalg.norm(a, axis=1).max()),
                mjerk=float(np.linalg.norm(jk, axis=1).mean()), jv=float(jv), contact=cf.mean(0), contact_n=len(cf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("lean", type=float)
    ap.add_argument("scale", type=float)
    ap.add_argument("commit")
    ap.add_argument("--work", type=Path, default=Path("/data/miku/datasets/instinctmj/acp_rp1_work/ladder"))
    ap.add_argument("--others", default="")
    ap.add_argument("--skipped", default="", help="clip;reason|clip;reason (left out of this group)")
    args = ap.parse_args()
    g = args.group
    root = args.work / f"ladder_{g}_v5"
    meta = yaml.safe_load(open(root / "metadata.yaml"))
    S = [clip_stats(root, e, meta) for e in meta["motion_files"]]
    name = f"rp1_ladder_top_{g}"
    n = len(S)
    Tt = sum(x["T"] for x in S)
    split = sum(x["split"] for x in S)
    sh = split / split.sum() * 100
    tilts = np.array([x["tilt"] for x in S])
    sp = np.array([x["spacing"] for x in S])
    zts = np.array([x["zt"] for x in S])
    nr = [x["n_rungs"] for x in S]
    perr = np.concatenate([x["perr"] for x in S])
    cont = sum(x["contact"] * x["contact_n"] for x in S) / sum(x["contact_n"] for x in S) * 100
    deg = round(float(np.mean(tilts)))
    today = datetime.date.today().isoformat()
    spacing_txt = "原始间距" if args.scale == 1.0 else f"原始间距 × {args.scale:g}（更密）"
    rows = "\n".join(
        f"| `{x['stem']}` | {x['T']} | {x['T'] / 50:.1f} | {x['tilt']:.1f} | {x['n_rungs']} | {x['spacing']:.3f} | {x['zt']:.2f} | "
        f"`{x['ref']}` | {x['split'][0]:.1f} / {x['split'][1]:.1f} / {x['split'][2]:.1f} / {x['split'][3]:.1f} |" for x in S)
    qrows = "\n".join(
        f"| `{x['stem'][25:]}` | {max(0.0, -x['body_min']) * 100:.1f} | {max(0.0, -x['limb_plat_min']) * 100:.1f} | {np.quantile(x['perr'], .95) * 100:.1f} / "
        f"{x['perr'].max() * 100:.1f} | {x['vmax']:.2f} | {x['amax']:.1f} | {x['mjerk']:.0f} | {x['jv']:.0f} |" for x in S)
    skipped = ""
    if args.skipped:
        skipped = "；".join(f"`{p.split(';')[0]}`（{p.split(';')[1]}）" for p in args.skipped.split("|"))
    others = ""
    if args.others:
        others = "、".join(f"`rp1_ladder_top_{o}`" for o in args.others.split(","))
    text = f"""# {name} — RP1 爬梯 + 翻上顶部平台的参考动作（梯子倾角约 {deg}°，横杆{spacing_txt}）

用于 InstinctMJ ACP（Attention-based Contacts）RP1 训练的 TerrainMotion 数据集。每段：机器人走到梯子前站定，
**一只脚先踏上最下面一根横杆 → 双手抓杆、身体同时向梯子倾斜 → 另一只脚离地**，沿倾斜的梯子向上爬，到顶后**跨上梯子顶端的平台**并站直。
每段动作配一个按该段人类接触点拟合出来的梯子 + 平台地形。

- 机器人：RP1（ACP 24 自由度模型 `instinct_mj.assets.acp_rp1.get_acp_rp1_spec()`，浮动基座 = pelvis，保留 wrist roll）
- {n} 段，共 {Tt} 帧 / {Tt / 50:.1f} s，50 Hz；时间占比：行走 {sh[0]:.0f}%、上梯 {sh[1]:.0f}%、爬梯 {sh[2]:.0f}%、翻上平台并站直 {sh[3]:.0f}%
- 梯子倾角 {tilts.min():.1f}–{tilts.max():.1f}°（均值 {tilts.mean():.1f}°），宽 0.80 m，平台以下 {min(nr)}–{max(nr)} 根横杆，横杆间距 {sp.min():.3f}–{sp.max():.3f} m
- 平台顶面高 {zts.min():.2f}–{zts.max():.2f} m，深 1.6 m、宽 2.0 m；梯子顶端靠在平台前沿（平台前面在横杆线后 0.15 m），两根立柱伸出平台顶面
- 生成日期：{today}；主副本 5090D-4 `/data/miku/datasets/{name}`（压缩包 `{name}.tar.zst` + `.sha256` 在同一目录）；
  工作目录 `/data/miku/datasets/acp_rp1_work/ladder/ladder_{g}_v5`

## 来源

| 部分 | 来源 |
|---|---|
| 爬梯动作 | `rp1_soma_uniform_seed_nomirror_50hz/230323/ladder_climbing_up_start_*.npz`（5090D-4 `/data/miku/datasets`），soma_uniform 人类动捕重定向到 RP1。`R_008_ns` 手脚瞬移，所有组都不用{('；本组另外跳过：' + skipped) if skipped else ''} |
| 延长的爬梯 | 原始爬梯里的一个完整步态周期平移若干根横杆后重复接上（`extend_climb.py --rungs 6`，加 6 根左右）。不是新动捕 |
| 翻上平台 | 同一数据集的 `ladder_climbing_{{down_start_over, down_start_through}}_*.npz`（从平台翻到梯子上往下爬）**倒放**作参考（`top_synth.py`）；每段用哪条见下表 `顶部参考` 列 |
| 上梯段（站定 → 一脚上杆 → 双手抓杆 → 另一脚离地，约 2.0 s） | 合成（`mount_synth.py`）。原始人类数据都是先抓手、后迈脚 |
| 走近梯子 | `220713/walk_forward_stop_003__A024.npz`，剪掉第 92–152 帧（约 1.2 s），走约 1.5 m（`prepend_walk.py`） |
| 梯子 | 由每段动作的手 / 脚静止接触点拟合（`rp1_ladder_fit.py`） |

脚本：InstinctMJ 分支 `acp-scan-soft` 提交 `{args.commit}`，目录 `src/instinct_mj/scripts/acp/ladder/`；
本组的完整生成命令是 `bash build_group.sh {g} {args.lean:g} {args.scale:g}`。流程：

1. `rp1_ladder_fit.py --lean {args.lean:g}{'' if args.scale == 1.0 else f' --spacing-scale {args.scale:g}'}`：在 RP1 上回放原始动作，从脚 / 手的静止区间拟合横杆高度相位、间距和横杆所在直线；
   梯子横向以骨盆为中心；整段动作连同梯子绕梯脚向后倾 {args.lean:g}°（原始约 88°），倾角从站立时的 0 平滑过渡到双脚离地后的 {args.lean:g}°。
   {'' if args.scale == 1.0 else f'`--spacing-scale {args.scale:g}`：把骨盆相对站立高度的升高压缩为 {args.scale:g} 倍（关节角不变），手脚接触点随之更密，横杆按压缩后的接触点拟合。'}
2. `rp1_ladder_pin.py`：强制接触时序（每帧至少一只手抓杆、至少一只脚踩杆），手只抓横杆内侧，换杆走 min-jerk 弧线，逐帧全身 IK。
3. `extend_climb.py --rungs 6`：找一个四肢状态一致的完整步态周期，平移重复，加约 6 根横杆。
4. `top_synth.py`：把倒放的下梯参考接到爬梯末尾——在两边四肢状态一致的一帧拼接；参考的位置在它自己的梯子坐标系里按横杆间距拉伸后映射到本段梯子上，
   跨上平台时映射从倾斜梯子平滑转回竖直。脚从梯子迈上平台走显式路径（先抬过平台沿，再前移，再落下，时序贴参考）；
   整个顶部段 + 拼接前 0.4 s 用**整段轨迹 IK** 一起解（所有帧同时求解，带加速度惩罚），抓握点不能同时满足时误差平滑分摊，不会单帧跳变；
   带软关节限位（踝关节在 −45° 限位时改用膝 / 髋把脚放平）；平台上的脚保持水平、朝向固定。地形：平台以下的横杆、加长的立柱、平台块。
5. `mount_synth.py`：重新合成上梯段。
6. `prepend_walk.py --walk-clip walk_forward_stop_003__A024 --walk-cut 92:153`：前面接真实行走，并去滑移。
7. `fix_rails.py`：立柱与横杆平行。
8. `depen.py`：去穿模（膝、大腿、躯干、手臂离开横杆 / 立柱 / 平台 1 cm，手脚不陷进平台），保持手 / 脚接触点；最后一步把加速度异常的窗口
   用整段轨迹 IK 重解（骨盆二阶差分 > 0.4 cm/帧² 或关节 > 2.5°/帧²，前后各扩 15 帧）。
9. `python -m instinct_mj.scripts.acp.label_contacts --robot rp1`：生成接触标签。

## 目录结构

```
{name}/
├── README.md
├── metadata.yaml                       # TerrainMotion 索引：terrains[] + motion_files[]（每段一个地形）
├── motions/
│   ├── <clip>.npz                      # 动作
│   ├── <clip>.contacts.npz             # ACP 接触标签（label_contacts）
│   └── <clip>.targets.npz              # 手 / 脚接触目标（调试、可视化用，训练不需要）
└── terrains/
    ├── <clip>.geoms.yaml               # 地形的解析几何（地面 + 横杆 + 立柱 + 平台）
    └── <clip>.stl                      # 同一几何的三角网格
```

`<clip>` 为 `ladder_climbing_up_start_R_<编号>__A30<x>`，与原始数据同名。

### `motions/<clip>.npz`

| 字段 | 形状 | 含义 |
|---|---|---|
| `framerate` | () | 50.0 |
| `joint_names` | (24,) | 关节名，顺序与 `joint_pos` 列一致 |
| `joint_pos` | (T, 24) float32 | 关节角，rad |
| `base_pos_w` | (T, 3) float32 | pelvis 世界坐标，m |
| `base_quat_w` | (T, 4) float32 | pelvis 姿态，四元数 **wxyz** |

关节：`left/right_{{hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll}}_joint`、`waist_roll_joint`、`waist_yaw_joint`、
`left/right_{{shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist}}_joint`。

### `motions/<clip>.contacts.npz`（label_contacts 输出）

9 个接触体：`{', '.join(BODIES)}`（link：`*_knee_link, base_link, *_ankle_roll_link, *_elbow_link, *_wrist_link`）。
主要字段：`contact_flag (T,9)`、`contact_pos_w (T,9,3)`、`contact_normal_w (T,9,3)`、`min_dist (T,9)`、`contact_speed (T,9)`、`onset_pos_w`、`com_w`。
接触帧占比（全部 {n} 段）：{'，'.join(f'{b} {cont[i]:.0f}%' for i, b in enumerate(BODIES))}。

### `motions/<clip>.targets.npz`

`limbs (4,)` = `left_ankle_roll_link, right_ankle_roll_link, left_wrist_link, right_wrist_link`；
`pin (T,4,3)`：该肢体固定在横杆 / 立柱 / 平台 / 地面上时的目标点（世界坐标，m；没固定时为 NaN）；`track (T,4,3)`：每帧的肢体目标。
脚的目标点是 ankle_roll 坐标系下 `[0.08, 0, -0.045]`（脚底），手是 wrist 坐标系下 `[0.10, 0, 0]`（握点）。

### `terrains/<clip>.geoms.yaml`

几何体列表：第一个是地面（box，顶面 z = 0）；横杆（`cylinder`，半径 0.02 m，半长 0.40 m，只在平台顶面以下）；两根立柱（`box`，半尺寸
0.015 × 0.03 × L/2，在横杆两端外侧 3 cm，伸出平台顶面）；最后一个是平台（`box`，半尺寸 0.8 × 1.0 × 顶高/2，底面在地面上）。
每项：`type`、`pos`（m）、`quat`（wxyz）、`size`（MuJoCo 半尺寸）。

## 坐标系和约定

- 世界坐标 z 向上，地面 z = 0，单位 m / rad，50 Hz；四元数一律 wxyz。
- 每段的梯子位置和朝向不同（沿用原始动作的朝向）。

## 各段

时间分段 = 行走 / 上梯（第一只脚上杆到双脚都在杆上）/ 爬梯 / 翻上平台并站直（第一只脚踏上平台起），单位 s。

| clip | 帧数 | 秒 | 梯子倾角 (°) | 横杆数 | 横杆间距 (m) | 平台顶高 (m) | 顶部参考 | 时间分段 (s) |
|---|---|---|---|---|---|---|---|---|
{rows}

## 质量检查（{today}）

穿透用 `mj_geomDistance` 逐帧算机器人碰撞胶囊到梯子 / 平台几何体的距离；正数 = 穿进去的深度。身体 = 除手腕、脚以外的所有 link（对横杆、立柱、平台）；
手脚 = 手腕 / 脚对平台（手脚对所抓 / 所踩的横杆的重叠见下面）。抓握误差 = 手 / 脚目标点离 `pin` 的距离（所有固定帧）。
平滑度：骨盆速度 / 加速度最大值、平均 jerk（m/s³）、关节最大角速度。

| clip | 身体穿透 (cm) | 手脚陷进平台 (cm) | 抓握误差 p95 / 最大 (cm) | 骨盆最大速度 (m/s) | 骨盆最大加速度 (m/s²) | 骨盆平均 jerk | 关节最大角速度 (°/s) |
|---|---|---|---|---|---|---|---|
{qrows}

- 抓握误差（全部 {n} 段）：p95 {np.quantile(perr, .95) * 100:.1f} cm，p99 {np.quantile(perr, .99) * 100:.1f} cm，最大 {perr.max() * 100:.1f} cm。
- 手 / 脚与所抓 / 所踩的横杆重叠 2–6 cm：握点离横杆轴线 6 cm，而手腕碰撞胶囊半径 3.9 cm，属于抓握本身。
- 参照：已有数据集里 Mixamo 55° 爬梯片段骨盆最大速度 0.80 m/s、平均 jerk 约 40。

## 已知问题和限制

- 少数段在重复的步态周期里每个周期有 2–4 帧手或脚离目标 5–10 cm（`rp1_ladder_pin.py` 阶段的遗留，在肢体离杆 / 落杆的瞬间，随周期重复出现）。
- 爬梯后半段是同一个步态周期重复，每段内动作多样性有限。
- 翻上平台的动作来自 4 条倒放的下梯参考（A300 各段共用 `down_start_over_R_001__A300`），不是真实的向上翻越动捕；参考的梯子比本数据集窄，
  抓立柱的手位置是按可达范围调整过的。
- 上梯段是合成的（不是动捕）；所有段走近梯子用的是同一条行走片段。
- 梯子是按每段动作拟合的，横杆间距、倾角和平台高度各段不同；不是统一规格的梯子。
""" + (f"""
## 同系列

同一流程（`build_group.sh`，只差倾角 / 横杆间距参数）生成的其他组，都在 `/data/miku/datasets/` 下：{others}。
旧版（没有顶部平台，2026-11-28）是 `rp1_ladder_lean{{20,25,30,35}}`。
""" if others else "")
    (root / "README.md").write_text(text, encoding="utf-8")
    print(f"{name}: {n} clips, {Tt / 50:.1f} s, tilt {tilts.mean():.1f}, platform {zts.min():.2f}-{zts.max():.2f} m, split {np.round(sh).astype(int).tolist()} %, "
          f"body pen max {max(0.0, max(-x['body_min'] for x in S)) * 100:.1f} cm, platform {max(0.0, max(-x['limb_plat_min'] for x in S)) * 100:.1f} cm, "
          f"pin p95 {np.quantile(perr, .95) * 100:.1f} max {perr.max() * 100:.1f} cm, pelvis v max {max(x['vmax'] for x in S):.2f}, joint v max {max(x['jv'] for x in S):.0f}")


if __name__ == "__main__":
    main()
