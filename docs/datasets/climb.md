# climb：攀爬（双手撑上高箱 / 攀岩墙）

两类：
- **climb_yzq**：yzq stk4 库里的 "climb" 组，双手撑上 0.6–0.76 m 的箱子，已进训练集。
- **攀岩墙**：厦大 ASC 实验室的 CIMI4D（XMU_V2）/ ChangSha、AscendMotion（ClimbingCap），只有原始数据和原始重定向，没进训练集。不是梯子。

本地预览：`datasets/climb/<版本>/`。

---

## climb_yzq_v1（当前训练用）

- 云端：`5090D-4:/data/miku/datasets/acp/acp_motions_rp1_climb_yzq_v1`（`report.json`、`penetration.json`，无 README）。原始数据 `5090D-4:/data/miku/datasets/raw/yzq_stk4_climb_vault_20261203/`（`clips/`、`groups.json`、`terrain.json` 行格式 `[cx,cy,cz,hx,hy,hz,yaw]`、`SOURCE.json`、`src_climb/`），源头 `4090-16:/data/yzq/PartyMimic/data/motions/rp1_paper_v1_ladder60x6_stk4`（yzq 的 Stage 1 库，只读）。
- 日期：12-03 17:47。
- 生成：`partymimic_to_acp --terrain-json ... --centre path`（1dce43f；climb 里 81 条带旋转箱子，按 quat 输出）+ `label_contacts --robot rp1`；`/data/miku/work/v20build/build_v20.sh`，worktree `/data/miku/work/InstinctMJ-climb`。
- 内容：or_climb 53、PHP highclimb 40 / lowclimb 40（双手撑上 0.6–0.76 m 的箱子，台上走一段再下来）、PARC teaser / boxes / climbing_up_down_terrain 37、PKO 3、PHP loco 1。PHP 部分和 `php.md` 里 yzq 的 php_rp1_pack 同源。
- 为什么：用户 12-03 要求"把 climb 和 vault 加入数据集"，补双手撑上箱的动作。
- 规模：174 段。穿模（球近似）≤ 7.8 cm（转换报告里 `min_gap` −120 cm 是高度场测法的假象：脚贴箱子侧面）；速度尖峰没修（踝 ≤ 3.8、骨盆 ≤ 1.6 m/s，大多来自 or_climb）。
- 状态：**未定稿**（没写 README、没打包、只在 5090D-4）。
- 用在：v20（一份权重 = parkour_v3 总权重，10.6%，每段 1.147684）。
- 本地预览：无。

## cimi4d_rp1（CIMI4D / XMU_V2 攀岩，原始重定向）

- 云端：原始 zip 和解压 `5090D-3:/data/miku/datasets/raw/holds_xmu_changsha_20261201/`（`XMU_V2.zip` 20 GB、`ChangSha_V1.0.zip`、`extracted/`、`Holds_Extract_ASC_XMU.py`；源站 `http://39.98.109.195:1000/api/public/dl/BkKWOiZp/`）；预处理 `5090D-3:/data/miku/datasets/cimi4d_xmu/{amass,smpl,wall}`（50 Hz）；重定向 `5090D-3:/data/miku/runs/cimi4d_rp1/{rp1,src,videos}`。
- 日期：12-01 22:25–23:27。
- 生成：`cimi4d_prep.py` → `retarget_all.sh`（hhtools Newton，预设沿用梅花桩，关掉防悬空）→ `render_climb.py`（左 RP1 + 墙 ×0.777，右源骨架；每段 `_wall_rp1.ply`、`_map.json`）；脚本 `5090D-3:~/acp_rp1_scratch/climbing/`。最初用 HTTP range 只取了 pkl / 网格 / 标定。
- 内容：12 段 XMU（0930_001/002/003/006/007/009、1023_wjy002/ym001/ym002/zpc001/004/006）。hhtools 不知道墙，手离墙中位 7–20 cm，抓点没钉上。
- 状态：**未定稿**（要用于训练得像爬梯那样做钉点和去穿模）。ChangSha 的 SMPL trans 和点云差 0.4–3 m、没有墙网格，没重定向；已知 6 段无全局位移、B001 标注缺失。
- 本地预览：`datasets/climb/cimi4d_rp1/`（12 段视频 + `_map.json`）。

## ascendmotion_core_20261201（AscendMotion / ClimbingCap）

- 云端：**不明**（5090D-2/3/4、4090-9、4090-16 的 `/data/miku` 下都没找到）。
- 内容：本地只有空的目录树 `AscendMotion_Dataset_Release_v1/{20240927JimeiYanwu,20240930JimeiYanwu,20241016JimeiYanwu,Camera_RT,Dataset_Train,Dataset_Test}`，没有文件。12-02 的爬梯调研里提到 AscendMotion/ClimbingCap 是岩壁攀爬，不是梯子。
- 状态：不明 / 没使用。
- 本地预览：`datasets/climb/ascendmotion_core_20261201/`（空目录）。
