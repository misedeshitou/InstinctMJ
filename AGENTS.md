# AGENTS.md — InstinctMJ

给在这个仓库里干活的 agent（Claude Code、Codex 等）看的。项目约定的细节在 `CLAUDE.md`（目录、分支、提交、记录），这里只写**在哪里工作**和最容易漏的几条。服务器的选卡、共卡、磁盘、代理等硬性规则以 `C:\A_renaissance\Code\AGENTS.md`（服务器上是 fleet 的同名文件）为准，不在这里重复。

## 改代码和调试默认在服务器上

- **改代码、跑调试、做验证都在云服务器上做**，不在本地 Windows 上改了再拷过去。本地只用来看代码、运行 `fleet` 脚本和跟用户沟通。
- 用 `bash ~/.claude/skills/fleet/fssh.sh <机器> '<命令>'`（或 `/fleet ssh`）在服务器上执行；改完的代码在服务器上 `git commit` 并 `git push`，本地要用时再 `git pull`。不要用 rsync / scp 把本地代码覆盖到服务器。
- **动手前先 `git fetch`，确认分支是 `g1_scan_reconstruct` 且和 `origin/g1_scan_reconstruct` 一致**（`git status -sb`；2026-12-15 起的默认分支，2026-12-21 由 `g1_scan_reconstract` 改名，旧分支已删；G1 + 扫描模型；`acp_origin_reconstruct_g1` / `acp_origin_reconstruct` / `acp_reconstruct` 只在用户明确要求时改）。服务器上有很多旧 worktree（`~/InstinctMJ` 可能还停在 `acp-scan-soft`，`/data/miku/work/*` 是分离的旧提交），不要在过期的副本里提交。
- **所有改动默认都提交到 `g1_scan_reconstruct`**（用户 2026-12-15 要求），包括 `docs/plans/`、`docs/HISTORY.md` 等文档。用户说某个文件"在某个分支上"、或者文件最早是在别的分支上写的，也照样在 `g1_scan_reconstruct` 上改、push；只有用户明确要求时才同步到 `acp_origin_reconstruct_g1` 等旧分支（`git checkout <分支> -- <文件>` 或 cherry-pick），同步后两边的内容要一致。`g1_scan_reconstruct` 已经检出在别的 worktree、主仓库切不过去时，在主仓库 `git switch --detach origin/g1_scan_reconstruct` 后提交，再 `git push origin HEAD:g1_scan_reconstruct`，不要在别人正在用的 worktree 里改。
- 调试和评测用 `launch.sh --mode debug|eval`（或 `run.sh debug|eval`）启动，让脚本选卡；不要自己占卡。纯 CPU 的检查（import、构造 cfg、小张量测试）也要设 `CUDA_VISIBLE_DEVICES=""`。跑完确认进程已退出。
- 数据集用 `ACP_DATASET=<目录>` 指定，不要往仓库里放数据。

## 提交前

- 先验证，再提交，马上 push；至少能 import，再按改动跑相关脚本、短训练或评测。
- 提交说明和 `docs/HISTORY.md` 都要写：为什么改、改了什么、开关和默认值、怎么验证的、实验效果（没出来先写"待补"）。
- 用户要的改动**默认开启**，用环境变量或配置项留一个回到旧行为的开关，并写在说明里。

## 失败（终止）条件的约定（2026-12-04）

- **Stage 1**（RP1）和同事的 PartyMimic 一致：骨盆高度 `|z − z_ref|` > 0.25 m、倾斜 `|R_zz − R_zz_ref|` > 0.8、骨盆水平距离 > 0.5 m，每步和同一时刻的参考帧比较（窗口 0），不加脚、躯干终止。`ACP_STAGE1_TERMS=0` 回到 Stage 1 也用评测失败集。
- **Stage 2 / 3** 和鲁棒评测（`eval_tracker`）用同一套距离检查：任何时刻骨盆水平 / 竖直偏差 > 1.0 m，片段结束时水平 > 0.5 m、竖直 > 0.25 m；摔倒（`pelvis_fall`）的倾斜判据和同事的一样，`|R_zz − R_zz_ref|` > 0.8。
- 失败判断只写在 `src/instinct_mj/tasks/acp/mdp/failure.py`，环境终止、想象 rollout 和评测脚本共用，不要在别处另写一份。
