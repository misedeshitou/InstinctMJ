# amass_stairs：AMASS KIT 真实楼梯

人类动捕：AMASS（SMPL-H）KIT 被试 3、167、183、359、423、424、425、513 的上下楼梯 take，共 195 条（`5090D-3:/data/miku/datasets/amass-smplh-kit`，从 H20-1 上 pummpkin 的 AMASS 全集拷来的 KIT 子集）。
和 `stairs`（BONES-SEED 规则楼梯）是两个来源。
训练格式目录 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_amass_stairs_<版本>`（5090D-3 有 v1、v2 副本）。
本地预览：`datasets/amass_stairs/<版本>/`。

---

## amass_stairs_v3（当前训练用）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_amass_stairs_v3`（FIX_NOTES、`repair.yaml`）。
- 日期：11-29 15:33。
- 生成：`repair_glitch_frames repair amass_stairs_v2 --select-flagged --stance none`（367d661）。
- 相对 v2：修 126 段的骨盆速度忽大忽小：旧 Newton 重定向 CSV 的根节点会冻住 1–3 帧再一下追上，隔帧取到 50 Hz 后骨盆速度跳。只插值尖峰，不钉脚（这个来源脚不瞬移）；2060 / 44125 帧改动，7 段改成从静止起步。
- 规模：180 段。
- 状态：FIX_NOTES 写"未定稿"，随合并集 v8 定稿（11-30）。
- 用在：v7–v20。
- 本地预览：`datasets/amass_stairs/amass_stairs_v3/`（原 data_fix_start/amass_stairs_fix，修前修后对比 + index.md）。

## amass_stairs_v2

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_amass_stairs_v2` + `.tar.zst`（README、`EXCLUDED.txt`）；5090D-3 有副本。工作目录 `5090D-3:/data/miku/datasets/acp_rp1_work/amass_stairs_oldcsv`。
- 日期：11-28 20:53。
- 生成：动作用旧的平地 hhtools Newton CSV（`5090D-3:/data/miku/datasets/amass-smplh-kit_rp1_stairs`，100 Hz、28 DoF），只做刚体变换和 100 → 50 Hz，**不跑 IK**；地形重建：台阶高度改成 CSV 里支撑脚实际站的高度 → 整宽楼梯（拟合爬升方向后转正）→ 每级 4 cm 悬空踏板、没有立面（`src/instinct_mj/scripts/acp/amass_stairs/`，63c6b9a）。
- 相对 v1：放弃 interaction-mesh 重定向 + leg_ik_fix，改用旧平地 CSV + 按脚落点重建的悬空踏板。
- 为什么：旧平地重定向上楼时把支撑脚往下拉（台阶比网格低约 12%，且不均匀），直接用交互网格那次的地形脚会陷进台阶 1–9 cm；立面会顶脚尖（用户要求去掉立面）。
- 规模：180 段 / 61694 帧 / 20.6 min。剔除 15 条（用户定：小腿/膝盖陷进踏板 > 5 cm 的 14 条 + 无台阶的 1 条；斜走 21–27° 的 2 条保留）。量测只信 `measure_gap.py`。
- 状态：**定稿**（11-28 用户看视频确认）。
- 用在：amassstairs_v1–v6。
- 本地预览：无（原始楼梯视频在 `5090D-3:/data/miku/datasets/amass-smplh-kit_rp1_stairs_videos`）。

## amass_stairs_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_amass_stairs_v1`（README）；工作目录 `5090D-3:/data/miku/datasets/acp_rp1_work/amass_stairs`，重定向输出 `5090D-3:/data/miku/runs/amass_stairs_rp1/terrain`。
- 日期：11-28 18:18。
- 生成：按人脚落点重建楼梯（同梅花桩的 `stones.py`）→ hhtools interaction-mesh 在楼梯上重定向 → `ground_fix` → `stl_to_box_geoms` → `r2r_to_acp` → `leg_ik_fix --limbs legs arms`。
- 规模：192 段 / 22.2 min（3 条 IK 修不好剔除）。
- 状态：**弃用**（搁置，被 v2 取代）。
- 用在：无。

## 其他

- `5090D-3:/data/miku/datasets/amass-smplh-kit_rp1_slope`（+ `_videos`，11-28）：KIT 斜坡 take 的 RP1 平地重定向，没做成数据集，未使用。
