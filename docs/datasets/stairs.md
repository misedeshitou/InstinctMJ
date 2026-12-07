# stairs：BONES-SEED 规则楼梯

和 `amass_stairs`（AMASS KIT 真实楼梯）是两个来源。本地预览：`datasets/stairs/<版本>/`。

---

## stairs_v1（唯一版本，当前训练用）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_stairs_v1` + `.tar.zst`（README、`report.json`）；5090D-3 有副本。工作目录 `4090-9` / `5090D-4:/data/miku/work/rp1_stairs_getup_v1`（5090D-17 上的副本 12-07 已删）。
- 日期：11-27 20:51（打包 11-28 14:51）。
- 生成：BONES-SEED RP1 库 `rp1_soma_uniform_seed_nomirror_50hz`（GMR 重定向到 `rp1_3_1`，28 DoF；5090D-4 和 4090-9 的 `/data/miku/datasets/`）里 34 条 `stairs_climbing_*`（演员 A300 / A301，不要 `stairs_slip`、`stair_slide_down`）→ `gmr_to_pm.py` 转 PartyMimic 布局 → I-supermimic `tools/data/stairs_terrain.py`（分支 `terrain-force` 5766f7c）每个演员拟合一套规则楼梯 → `partymimic_to_acp` + `label_contacts`。MOTION_FOLDER 691601f。
- 内容：A300 rise 0.128 / tread 0.174 m，A301 rise 0.138 / tread 0.188 m；每段 4–11 级，顶 0.58–1.52 m；支撑高度残差 ≤ 2.4 cm，穿模 ≤ 2.8 cm。
- 规模：34 段，7082 帧 / 2.4 min。
- 已知问题（12-02 查明）：踏面 17.4 / 18.8 cm 比 RP1 脚底（23 cm）短，站在台阶上时脚底在台阶上的比例中位只有 72%（上楼脚跟全悬空、下楼脚尖全悬空，32% 的帧 < 0.7）；amass_stairs_v3 是 92%。用户决定**不改地形，只把权重减半**（每段 1.762032 → 0.881016，占比 4.5% → 2.3%），见合并集 v16。以后要改地形先问用户方案（踏板加深 / 加 nosing / 按落脚点拟合）。
- 状态：**定稿**（11-27 用户看视频确认）。
- 用在：从 parkour_box50_stairs_v1 起的所有合并集（v16 起权重减半）。
- 本地预览：`datasets/stairs/stairs_v1/`（原 stairs_v1_ref_v14：从训练集 v14 渲染的参考动作 + `data_checks.yaml`，12-02）。
