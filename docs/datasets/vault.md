# vault：撑越 / 跨箱（yzq 的 RP1 parkour 重定向）

和 `parkour`（PKO001/002 共 24 段，几乎不撑手）不同，这里的数据来自 yzq 在 4090-16 上对 hhtools parkour 全部 143 条动捕的 RP1 重定向（**yzq 的数据，只读，拷到自己目录再用**）：
- 切段清洗后的库：`4090-16:/data/yzq/PartyMimic/data/motions/rp1_parkour`（272 段，120 fps，`joint_pos` 28 维，`terrain.json` 箱子，接触标签 `rp1_parkour_contacts/labels.npz`）。
- 整条未切的重定向：`4090-16:/data/yzq/PartyMimic/data/retarget/rp1_parkour/`（`<clip>.npz` + `.json`，高度场地形，没修穿模）。
- yzq 的 Stage 1 训练库 `4090-16:/data/yzq/PartyMimic/data/motions/rp1_paper_v1_ladder60x6_stk4`（1205 条）里的 vault 组。
双手撑、脚不踩箱的片段集中在 PKO003（0.64 m）、PKO007/012（0.66 m）、PKO008（0.68 m）、PKO014（0.77 m）。
训练格式 `5090D-4:/data/miku/datasets/acp/acp_motions_rp1_vault_*`。本地预览：`datasets/vault/<版本>/`。

---

## vault_yzq_stk4_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_vault_yzq_stk4_v1`（`report.json`、`penetration.json`，无 README）。原始数据 `5090D-4:/data/miku/datasets/raw/yzq_stk4_climb_vault_20261203/`（`clips/` 214 个 npz 解开了软链接、`groups.json`、`terrain.json`、`SOURCE.json` 记录每条原来链接到 rp1_import_v1 / rp1_accept / rp1_paper_v1_ladder_fix 哪个目录；`src_vault/`）。
- 日期：12-03 17:47。
- 生成：`partymimic_to_acp --terrain-json ... --centre path`（1dce43f 新加 `--terrain-json`，非 0°/90° 的箱子带 quat 输出）+ `label_contacts --robot rp1`；合并脚本 `/data/miku/work/v20build/build_v20.sh`，worktree `/data/miku/work/InstinctMJ-climb`。
- 内容：yzq stk4 库的 "vault" 组：PARC reverse / dash / speed vault 27 段，PKO001/002/007/008/014 共 13 段。几乎不撑手。
- 为什么：用户 12-03 要求"把 climb 和 vault 加入数据集"。
- 规模：40 段。穿模（球近似）≤ 7.8 cm；速度尖峰没修。
- 状态：**未定稿**（没写 README、没打包、只在 5090D-4）。
- 用在：v20（一份权重，10.6%）。
- 本地预览：无。

## vault_yzq_full_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_vault_yzq_full_v1` + `.tar.zst`（README，4.5 MB）；5090D-2 有副本。原始整条重定向拷在 `5090D-4:/data/miku/datasets/raw/rp1_parkour_yzq_20261201/retarget_rp1_parkour/`（12-02），中间格式 `pm_vault_full_50hz/`。视频 `5090D-4:/data/miku/runs/vault_yzq/videos_full_v1/`。
- 日期：12-02 生成（00:27 渲染），README / 打包 12-03 16:57。
- 生成：`parkour_lib_to_pm --fit-boxes --takes PKO002 PKO003 PKO014`（e32fef8，高度场每个平顶区域拟合一个箱子，120 → 50 Hz，转到沿 +x）→ `partymimic_to_acp --group-sub '_\d+(_p\d+)?$' --centre path` → `label_contacts`。
- 相对 vault_yzq_v1：**改用整条未切的重定向**。v1 用 yzq 切段清洗后的库，切段因为自碰撞/穿模/箱子超过 16 个把过箱那一瞬间几乎都切掉了（108 段只有 7 段骨盆真正越过箱子，双手撑越完整过箱 0 段）。现在 41 条全部过箱；只取长方形箱子的 3 个 take。
- 内容：PKO002 / 003 / 014 = 0.49 / 0.64 / 0.77 m 箱子，12 / 17 / 12 条；7 条双手撑越（pko003_07/10/11/12、pko014_06/07/09）、6 条单手、14 条手撑 + 脚踩箱、7 条踩上再下、7 条鱼跃式飞越。
- 为什么：Stage 3 的 vault 地形要的是撑越，但参考动作里几乎没有手撑，planner 不给手的目标。用户选了方案 A（整条，先不修穿模）。
- 规模：41 段，21283 帧 / 7.1 min。
- 已知问题（**没修**）：过箱穿模大多 5–30 cm，pko014_10/11 达 41–48 cm；速度尖峰（fix_start_glitch check 37/41 段 body fail，踝 6.2 / 骨盆 3.5 m/s），build 里这一步是 `|| true`。
- 状态：写了 README 并打包，但内容上**未修复**；memory 记"未定稿"。
- 用在：v19、v20（总权重 = parkour_v3，每段 4.870658）。
- 本地预览：`datasets/vault/vault_yzq_full_v1/`（视频、`index.md`、`stats.tsv`）。

## vault_yzq_v1

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_vault_yzq_v1`（`report.json`，无 README）；5090D-2 有副本。原始拷贝 `5090D-4:/data/miku/datasets/raw/rp1_parkour_yzq_20261201/{rp1_parkour,rp1_parkour_contacts}`，中间格式 `pm_vault_50hz/`。视频 `5090D-2:/data/miku/runs/vault_yzq/videos_v1/`。（另有 11-26 的旧拷贝 `5090D-3:/data/miku/datasets/raw/yzq_partymimic_rp1_parkour/`，有 SOURCE.txt，md5 核对过。）
- 日期：12-01 23:25。
- 生成：`parkour_lib_to_pm` + `partymimic_to_acp --group-sub ... --centre path`（d5b5f5f），取 PKO002/003/007/008/012/014，没有箱子的 15 段丢掉。
- 规模：108 段（61 段无手撑、17 单手撑越、17 双手撑越、7 踩上箱顶、6 手撑 + 踩箱，按"手离箱 < 4 cm"判）。
- 状态：**弃用**（过箱时刻被切掉，见上）。
- 用在：无。
- 本地预览：`datasets/vault/vault_yzq_v1/`（视频、`index.md`、`hand_stats.tsv`、`summary_*.yaml`）。
