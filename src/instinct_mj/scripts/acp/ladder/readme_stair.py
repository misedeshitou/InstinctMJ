"""README of the v10 RP1 ladder datasets (stair-like mount + stair-like step-over), from the data, the build log and qa.json.

    python readme_stair.py group <dataset dir> <group> <lean deg> <spacing scale> <commit> [--work W]   (one lean group, writes <dir>/README.md)
    python readme_stair.py train <dataset dir> <commit> <group> ...                                    (the ACP training form)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import yaml

EXCLUDED = {"lean35": 35, "lean35_s08": 35, "lean40": 40}
SKIP_SRC = "R_008_ns（手脚瞬移，所有组都不用）"


def clip_geom(geoms):
    rungs = sorted([g for g in geoms if g["type"] == "cylinder" or (g["type"] == "box" and max(g["size"]) > 0.2 and min(g["size"]) < 0.04
                    and abs(g["size"][2]) < 0.04 and g["size"][1] > 0.2)], key=lambda g: g["pos"][2])
    rungs = [g for g in rungs if g["type"] == "cylinder"] or rungs
    C = np.array([g["pos"] for g in rungs], float)
    d = np.diff(C, axis=0)
    spacing = float(np.median(np.linalg.norm(d, axis=1)))
    incl = float(np.degrees(np.arctan2(np.median(d[:, 2]), np.median(np.linalg.norm(d[:, :2], axis=1)))))
    plat = [g for g in geoms[1:] if g["type"] == "box" and min(g["size"]) > 0.1]
    zP = max(g["pos"][2] + g["size"][2] for g in plat) if plat else float("nan")
    return dict(n_rungs=len(rungs), spacing=spacing, incl=incl, first=float(C[0, 2]), top=float(C[-1, 2]), zP=float(zP))


def parse_log(path: Path):
    """per clip: mount variant (stand distance), top variant (rail grip), check_pen body / hands-feet; skipped clips with the reason"""
    info, skipped, pending = {}, [], None
    stage = ""
    for line in path.read_text().splitlines():
        if line.startswith("== ["):
            stage = line
            continue
        m = re.match(r"\s+variant: (.*)", line)
        if m:
            pending = m.group(1)
            continue
        m = re.match(r"ladder_climbing_up_start_(\S+?): (.*)", line)
        if m:
            c, rest = m.group(1), m.group(2)
            if "skipped" in rest:
                skipped.append((c, "上梯合成失败" if "mount" in rest else ("上平台合成失败" if "step-over" in rest else "无法接入"), rest))
            elif "top_stair" in stage and pending:
                info.setdefault(c, {})["top"] = pending
            elif "mount_stair" in stage and pending:
                info.setdefault(c, {})["mount"] = pending
            pending = None
            continue
        m = re.match(r"(R_\S+)\s+body\s+(-?[\d.]+) cm .*hands/feet\s+(-?[\d.]+) cm", line)
        if m and "check_pen" in stage:
            info.setdefault(m.group(1), {})["pen"] = (float(m.group(2)), float(m.group(3)))
    return info, skipped


def group_rows(root: Path, work: Path, group: str):
    meta = yaml.safe_load(open(root / "metadata.yaml"))
    qa = {Path(x["clip"]).stem if "/" in x["clip"] else x["clip"]: x for x in json.load(open(work / f"ladder_{group}_v10" / "qa.json"))}
    info, skipped = parse_log(work / f"build_{group}_v10.log")
    rows = []
    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        short = stem.split("ladder_climbing_up_start_")[-1]
        mo = np.load(root / e["motion_file"])
        geoms = yaml.safe_load(open(root / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
        q = next(v for k, v in qa.items() if k.endswith(short))
        g = clip_geom(geoms)
        inf = info.get(short, {})
        sd = re.search(r"stand ([\d.]+) m", inf.get("mount", ""))
        gr = re.search(r"grip ([\d.]+) m along the rail, reach limit ([\d.]+) m", inf.get("top", ""))
        pen = inf.get("pen")
        rows.append(dict(clip=short, T=len(mo["base_pos_w"]), fps=float(mo["framerate"]), q=q, g=g,
                         stand=float(sd.group(1)) if sd else float("nan"),
                         grip=(float(gr.group(1)), float(gr.group(2))) if gr else None, pen=pen))
    return rows, skipped


def phases(q):
    T = q["T"]
    return dict(approach=q["tm"], mount=q["tc0"] - q["tm"], climb=q["tc1"] - q["tc0"], top=q["t1"] - q["tc1"], stand=T - q["t1"])


COMMON_PIPELINE = """\
| 部分 | 来源 |
|---|---|
| 爬梯动作 | `rp1_soma_uniform_seed_nomirror_50hz/230323/ladder_climbing_up_start_*.npz`（5090D-4 `/data/miku/datasets`），soma_uniform 人类动捕重定向到 RP1 |
| 延长的爬梯 | 原始爬梯里一个完整步态周期平移若干根横杆后重复接上（`extend_climb.py --rungs 6`），不是新动捕 |
| 走近梯子 | `220713/walk_forward_stop_003__A024.npz`，剪掉第 92–152 帧，走约 1.5 m 后停下（`prepend_walk.py`） |
| 上梯（站定 → 双手抓杆 → 一脚像上台阶一样踏上第一根横杆 → 另一脚离地） | **程序化合成**（`mount_stair.py`） |
| 上平台（手沿立柱上移 → 脚踏上最上一根横杆 → 一脚上平台、松同侧手 → 另一脚上平台、松另一只手、站直 → 往前一步站定） | **程序化合成**（`top_stair.py`），不用任何下梯倒放 |
| 梯子 | 由原始动作的手 / 脚静止接触点拟合，整体向后倾（`rp1_ladder_fit.py`） |

脚本：InstinctMJ 分支 `acp-scan-soft`，目录 `src/instinct_mj/scripts/acp/ladder/`，提交 `{commit}`（`top_stair.py` 5428d1f、`mount_stair.py` 5689caa、
`build_group.sh` 的 `TOP=stair` / `MOUNT=stair` / `EXT_FROM` / `HANDS`）。拟合、接触时序、延长爬梯沿用 v7（`ladder_<组>_v7_stages/ext`，脚本 e34c2d6）。
一组的生成命令：`VER=v10 EXT_FROM=<v7 ext> TOP=stair MOUNT=stair HANDS=capsule bash build_group.sh <组> <倾角> <间距比例>`。流程：

1. `rp1_ladder_fit.py` → `rp1_ladder_pin.py` → `extend_climb.py --rungs 6`（v7）：拟合梯子、强制接触时序（爬梯时每帧至少一只手抓杆、一只脚踩杆）、加长爬梯。
2. `top_stair.py`：在"一只脚刚踩上横杆 K、另一只脚在 K−1（或 K−2）、至少一只手抓着"的一帧接入。平台顶面放在横杆 K+1 的高度（平台替代这根横杆，最后一步
   抬一个横杆间距），K+1 以上的横杆去掉，立柱沿梯子伸出平台 1.0 m，平台前壁在平台高度处的横杆线后 0.10 m（深 1.6 m、宽 2.0 m）。
   接入前抓在被删横杆上的手改抓同高度的立柱（内侧、靠攀爬者一侧 5 cm）。之后逐帧全身 IK：质心沿横杆方向移到支撑脚上，脚走"先抬高、再前移、再落下"的台阶轨迹，
   平台上的脚底放平、朝前；骨盆 / 关节从爬梯姿态渐变到站立姿态（走路片段最后一帧）；手握着时前后方向的平衡交给手，松手后质心回到双脚之间。
   立柱握点每段试几组（沿立柱平台以上 0.7 / 0.9 / 0.5 m，水平伸出限制），取第一组达标（握点误差 ≤ 5 cm、骨盆 ≤ 2.5 m/s、四肢 ≤ 3.5 m/s）的。
3. `mount_stair.py`：走近、停下，双脚并排站定，领先脚的前脚掌离第一根横杆水平 0.32 m（不行时 0.28 / 0.24 m）；双手先后抓杆（够不到原握点时先抓低一根，
   踏上去后再逐只手换上去）；质心侧移到支撑脚；领先脚按台阶轨迹踏上第一根横杆；身体跟上；第二只脚从站立点迈上它的第一根横杆，接回原始爬梯。
4. `prepend_walk.py`：前面接真实行走（去滑移）。`fix_rails.py`：立柱与横杆平行。
5. `depen.py --hands capsule`：去穿模（身体离开横杆 / 立柱 / 平台 1 cm），保持手脚接触点，加速度异常的窗口用整段轨迹 IK 重解。
6. `python -m instinct_mj.scripts.acp.label_contacts --robot rp1`：接触标签。`ladder_qa.py`：QA。

手的模型：训练用的 24 自由度 RP1 不带手，手腕是一个碰撞胶囊（半径 3.9 cm）。握点 = `*_wrist_link` 坐标系 [0.10, 0, 0]，抓横杆时在横杆轴外 6 cm、
抓立柱时在立柱轴内侧 / 攀爬者一侧各 5 cm。训练时腕部靠近被标签指向的杆就"吸附"（`tasks/acp/grasp.py`，`ACP_GRASP=1`，0bf7a10 起默认打开，
扣上距离 6 cm）。按这套规则逐次检查：抓立柱 94–100% 能扣上，抓横杆 78–100%（见下文"已知问题"）。
"""

FORMAT = """\
## 文件格式

- `motions/<clip>.npz`：`base_pos_w` (T, 3) 骨盆位置 [m]，`base_quat_w` (T, 4) 骨盆姿态（w, x, y, z），`joint_pos` (T, 24) 关节角 [rad]，`joint_names` (24,)，
  `framerate` = 50 Hz。世界坐标 z 向上，地面 z = 0。
- `motions/<clip>.contacts.npz`：ACP 接触标签（`label_contacts --robot rp1`）：`contact_flag` (T, 9)、`contact_pos_w` (T, 9, 3)、`contact_normal_w`、
  `min_dist`、`contact_speed` 等，9 个身体依次为 `body_names` 里的顺序（双脚 0/1 … 双手 7/8）。
- `motions/<clip>.targets.npz`：流水线的接触目标：`pin` (T, 4, 3) 钉住时的目标点（NaN = 自由），`track` (T, 4, 3) 跟踪目标，`limbs` = 左脚、右脚、
  左腕、右腕。训练不读，调试 / 可视化用。
- `terrains/<clip>.geoms.yaml`：地形的解析几何（地面盒、横杆圆柱 半径 2 cm、两根立柱盒 1.5 × 3 cm、平台盒），`terrains/<clip>.stl` 是同一几何的网格。
- `metadata.yaml`：TerrainMotion 索引，`terrains[]` 和 `motion_files[]`，每段一个地形。
"""


def write_group(args):
    root, work = Path(args.dir), Path(args.work)
    rows, skipped = group_rows(root, work, args.group)
    fps = rows[0]["fps"]
    T = sum(r["T"] for r in rows)
    ph = {k: sum(phases(r["q"])[k] for r in rows) for k in ("approach", "mount", "climb", "top", "stand")}
    G = np.array([[r["g"]["incl"], r["g"]["spacing"], r["g"]["zP"], r["g"]["first"]] for r in rows])
    lines = [f"# {root.name} — RP1 走近梯子、上梯、爬梯、上平台（v10，梯子倾角约 {G[:, 0].mean():.0f}°{'，横杆间距 0.8 倍' if args.scale != 1.0 else ''}）", "",
             "用于 InstinctMJ ACP（RP1）训练的 TerrainMotion 数据集。每段：走到梯子前停下站定，双手抓杆，一只脚像上台阶一样踏上第一根横杆，沿倾斜的梯子往上爬，",
             "到顶后手扶两侧立柱、一级一级踏上平台，松手站直，往前一步站定。每段配一个按该段动作拟合的梯子 + 平台地形。", "",
             f"- 机器人：RP1（24 自由度 `instinct_mj.assets.acp_rp1.get_acp_rp1_spec()`，浮动基座 = pelvis），不带手（腕胶囊）",
             f"- {len(rows)} 段，共 {T} 帧 / {T / fps:.1f} s，{fps:.0f} Hz；时间占比：走近 + 站定 + 抓杆 {ph['approach'] / T * 100:.0f}%、上梯 {ph['mount'] / T * 100:.0f}%、"
             f"爬梯 {ph['climb'] / T * 100:.0f}%、上平台 {ph['top'] / T * 100:.0f}%、平台上站定 {ph['stand'] / T * 100:.0f}%",
             f"- 梯子倾角 {G[:, 0].min():.1f}–{G[:, 0].max():.1f}°（均值 {G[:, 0].mean():.1f}°），宽 0.80 m，横杆间距 {G[:, 1].min():.3f}–{G[:, 1].max():.3f} m，"
             f"最下一根横杆 {G[:, 3].min():.2f}–{G[:, 3].max():.2f} m",
             f"- 平台顶面高 {G[:, 2].min():.2f}–{G[:, 2].max():.2f} m，深 1.6 m、宽 2.0 m，前壁在平台高度处的横杆线后 0.10 m；立柱伸出平台 1.0 m（沿梯子）",
             f"- 生成日期：2026-12-02；定稿：2026-12-02（用户确认）；主副本 5090D-4 `/data/miku/datasets/{root.name}`（压缩包 `{root.name}.tar.zst` + `.sha256` 在同一目录）；",
             f"  工作目录 `/data/miku/datasets/acp_rp1_work/ladder/ladder_{args.group}_v10`（中间步骤 `_v10_stages`，构建日志 `build_{args.group}_v10.log`）", "",
             "## 来源和生成", "", COMMON_PIPELINE.format(commit=args.commit),
             f"本组：`--lean {args.lean:g}`、间距比例 {args.scale:g}。原始片段中不用的：{SKIP_SRC}。", ""]
    if skipped:
        lines += ["本组在 v10 合成中去掉的段：", ""] + [f"- `{c}`：{why}（{raw.split('(best: ')[-1].rstrip(')').split('), skipped')[0] if 'best' in raw else raw}）" for c, why, raw in skipped] + [""]
    lines += ["## 各段", "", "| 段 | 帧数 | 时长 s | 倾角 ° | 横杆间距 m | 平台高 m | 上梯站立距离 m | 立柱握点（沿立柱 m / 水平限制 m） | 爬梯双手离杆帧 | QA 尖峰 | 身体穿模 cm |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        grip = (f"{r['grip'][0]:.1f} / " + ("—" if r["grip"][1] > 5 else f"{r['grip'][1]:.2f}")) if r["grip"] else "—"
        pen = f"{r['pen'][0]:.1f}" if r["pen"] else "—"
        lines.append(f"| `{r['clip']}` | {r['T']} | {r['T'] / fps:.1f} | {r['g']['incl']:.1f} | {r['g']['spacing']:.3f} | {r['g']['zP']:.2f} | {r['stand']:.2f} | {grip} | "
                     f"{r['q'].get('offhn_frames', 0)} | {r['q']['spikes']} | {pen} |")
    lines += ["", "## 目录结构", "", "```", f"{root.name}/", "├── README.md", "├── metadata.yaml", "├── motions/<clip>.npz / .contacts.npz / .targets.npz",
              "└── terrains/<clip>.geoms.yaml / .stl", "```", "", "`<clip>` = `ladder_climbing_up_start_R_<编号>__A30<x>`，与原始数据同名。", "", FORMAT, KNOWN]
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{root}/README.md: {len(rows)} clips, skipped {len(skipped)}")


KNOWN = """\
## 已知问题和限制

- 上梯时第一次抓横杆，握点离横杆表面偏远（流水线把握点放在横杆表面外 6 cm，depen 又把腕胶囊往外推 2–4 cm）。按训练的抓握规则（扣上距离 6 cm）基本能扣上；
  在 4 cm 时有 10–40% 扣不上（0bf7a10 已改成 6 cm）。
- 上梯站立时手抓低一根横杆、身体前倾，倾角大的梯子前倾更多；上平台阶段约 6 s，比之前的倒放版（约 4.5 s）长。
- 爬梯中段沿用 v7 的动作（重定向 + 重复步态周期），髋 yaw 偶尔超过 25°（见各组 qa.json）。
- 同一批原始片段在各倾角组里重复出现（同一动作、不同梯子），不是独立动捕。
- 倾角 35° / 40° 的组（lean35、lean35_s08、lean40）**不在定稿数据集里**：上梯 / 上平台合成失败的段多（lean40 只剩 3 段），躯干前倾大。
  它们的 v10 数据保留在 `/data/miku/datasets/acp_rp1_work/ladder/ladder_{lean35,lean35_s08,lean40}_v10`，没有删除。
"""


def write_train(args):
    root = Path(args.dir)
    meta = yaml.safe_load(open(root / "metadata.yaml"))
    by = {}
    T = 0
    for e in meta["motion_files"]:
        mo = np.load(root / e["motion_file"])
        T += len(mo["base_pos_w"])
        by.setdefault(e.get("group", "?"), []).append(Path(e["motion_file"]).stem)
    lines = [f"# {root.name} — RP1 爬梯 ACP 训练格式（v10 定稿，倾角 20 / 25 / 30° 组）", "",
             f"由 {', '.join(f'`rp1_ladder_stair_{g}`' for g in args.groups)} 经 `ladder_to_train.py`（刚体变换到训练 tile 布局：朝梯子走的方向为 +x，"
             "骨盆路径 xy 中点在原点，地面换成 29 × 18 m 的 tile 地面；段名加组前缀，`group` = 组名）再 `merge_datasets` 合并而成。动作、接触标签、地形内容与各组相同。", "",
             f"- {len(meta['motion_files'])} 段，{T} 帧 / {T / 50:.1f} s，50 Hz：" + "，".join(f"{g} {len(v)} 段" for g, v in by.items()),
             f"- 定稿 2026-12-02（用户确认），主副本 5090D-4 `/data/miku/datasets/acp/{root.name}`（+ `.tar.zst` / `.sha256`）",
             "- 不含倾角 35° / 40° 的组（lean35、lean35_s08、lean40），它们的 v10 数据保留在 `acp_rp1_work/ladder/ladder_<组>_v10`。",
             "- 名字说明：`acp_motions_rp1_ladder_v5` 之前曾打算给 DH116S 五指手版（v8）用，但没有生成过；这里的 v5 就是本数据集。",
             "  之前的训练格式：ladder_v2 = v5 流水线（已定稿，训练集 v4–v13 使用），ladder_v3 = v6、ladder_v4 = v7（未定稿）。", "",
             "生成和每段的说明见各组 README（`/data/miku/datasets/rp1_ladder_stair_<组>/README.md`）；构建命令 `bash make_ladder_v5.sh`（同目录脚本）。", "",
             FORMAT.replace("`motions/<clip>.npz`", "`motions/<组前缀>_<clip>.npz`"), KNOWN]
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{root}/README.md: {len(meta['motion_files'])} clips")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("group")
    g.add_argument("dir"); g.add_argument("group"); g.add_argument("lean", type=float); g.add_argument("scale", type=float); g.add_argument("commit")
    g.add_argument("--work", default="/data/miku/datasets/instinctmj/acp_rp1_work/ladder")
    t = sub.add_parser("train")
    t.add_argument("dir"); t.add_argument("commit"); t.add_argument("groups", nargs="+")
    a = ap.parse_args()
    write_group(a) if a.cmd == "group" else write_train(a)
