# php：Perceptive Humanoid（PHP）参考动作

官方 perceptive_humanoid_release 里 PHP 只有 G1 23 DoF，RP1 只有 Ladder。PHP 的 RP1 版是 yzq 做的。目前**没有单独转成 ACP 训练格式**；其中 highclimb / lowclimb / loco 的一部分经 yzq stk4 库进了 `climb_yzq_v1`（见 climb.md）。
本地预览：`datasets/php/<版本>/`。

---

## php_rp1_yzq_20261128（yzq 的 RP1 重定向，原始拷贝）

- 云端：`5090D-4:/data/miku/datasets/raw/php_rp1_yzq_20261128/`（`php_rp1_pack/`：catalogue.csv、clips/、motions.pkl、quality.json、sidecars/、terrain_library.yaml；`rp1_php_pm/`；`php_rp1_pack.log`），12-01 原样从 `4090-16:/data/yzq/PartyMimic/data/retarget/php_rp1_pack` 拷来（sha256 核对一致，158 MB）。yzq 的脚本在 `4090-16:/data/yzq/PartyMimic/tools/data/`。
- 日期：yzq 11-28 生成，12-01 拷贝。
- 内容：296 条、60.4 min、50 fps，全部 accepted：loco 100、highclimb 40、lowclimb 40、highstep 60、lowstep 56；每条有自己的地形（flat 50 条）。机器人 rp1_24dof（yzq 的 `UFO_ACP_rp1/.../robot_24dof_acp.xml`），用之前要核对关节顺序 / 自由度。
- 另：ysy 在 `5090D-2:/data/ysy/ACP_P_T1/wt_php100/data/motions/rp1_php100` 有 high-climb 子集。
- 状态：原始数据，**未定稿、未转训练格式**（不写 README / 不打包）。
- 本地预览：`datasets/php/php_rp1_yzq_20261128/`（lowclimb、lowstep 各 1 段视频）。

## PHP_g1_23dof（官方 G1 版）

- 云端：`5090D-4:/data/miku/datasets/raw/perceptive_humanoid_release_data-20261121/`（`PHP_g1_23dof.tar.gz`，解压在 `x/PHP/g1_23dof/php_g1_23_first_variant_g5_refreshed_v2`；同目录还有 `Ladder_rp1_28dof.tar.gz`、`Ladder_g1_29dof.tar.gz`、SHA256SUMS）。
- 日期：11-21 下载（目录 11-27）。
- 状态：没使用（G1 机器人）。
- 本地预览：`datasets/php/PHP_g1_23dof/`（只有空的目录结构 `PHP/g1_23dof/php_g1_23_first_variant_g5_refreshed_v2`）。
