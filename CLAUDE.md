# InstinctMJ 项目约定

## 目录

- `src/`：代码。仓库里只放代码、机器人模型和文档。
- **数据集只放云端存储**（服务器 `/data/miku/datasets/...`，定稿包在 4090-B NAS），不进 git，也不放进代码目录。原始动捕（fbx / bvh / c3d）和 `.tar.zst` 已在 `.gitignore` 里。
- `datasets/`（git 忽略）：从服务器拷回本地的数据集预览视频，按 `datasets/<场景>/<版本>/` 存放，场景名和 `docs/datasets/<场景>.md` 一致。
- `logs/`（git 忽略）：训练、评测产物。`logs/eval/<run>_<checkpoint>/` 放评测结果和渲染视频，`logs/instinct_rl/` 放 checkpoint，`logs/tb/` 放 tensorboard。
- `docs/HISTORY.md`：代码改动和训练/评测记录。
- `docs/datasets/`：数据集归档，每个场景一个文件，每个版本一节。

## 分支和提交

- **默认分支 `g1_scan_reconstruct`**（2026-12-15 起，2026-12-21 由拼错的 `g1_scan_reconstract` 改名，旧分支已删；G1 + 扫描模型，已合并 `acp_origin_reconstruct_g1`）：所有改动都在这个分支上做、提交、push 到 `origin/g1_scan_reconstruct`。动手前 `git status -sb` 确认分支，不是就先切过去；服务器上的 worktree 同理。`acp_origin_reconstruct_g1` / `acp_origin_reconstruct`（RP1）/ `acp_reconstruct`（保留抓握）不再默认改动，只有用户明确要求时才在上面提交。
- **默认配置 = 推荐配置，复现只需 checkout 提交**：用户定下的训练设置直接写成代码默认值（不加新开关、不靠启动脚本传参），三个阶段只传起点 checkpoint / 预训练 planner 的路径。
- **先验证，再提交，及时 push**：每次改动都要验证（至少能 import / 编译，再按改动跑相关脚本、短训练或评测），验证通过就马上 commit 并 push，不攒未提交的改动。没验证过的不提交；只能做部分验证时，在提交说明和 HISTORY 里写清楚验证到哪一步、还差什么。
- **提交说明和记录都要写**：为什么改（原因）、具体改了什么、开关和默认值、怎么验证的、**改动后的实验效果**（有对照就给对照和数字）。实验结果当时还没出来就先写"待补"，出结果后补到 HISTORY 同一节并 push。

## 每次都要更新记录

- **代码改动**：提交后在 `docs/HISTORY.md`「改动记录」当天最上面加一节：为什么改、具体改了什么、开关和默认值、怎么验证的、改动后的实验效果（没出来先写"待补"，出结果后补上）。
- **训练 / 评测**：启动时在「训练 / 评测记录」最上面加一节（代码 commit、数据集版本、开关、机器、验证什么），出结果后补上结果和结论。
- **数据集**：产出新版本（包括合并训练集换版本）后，在 `docs/datasets/<场景>.md` 最上面加一节：云端目录、日期、来源和生成方式、相对上一版改了什么和为什么、规模、状态（定稿/未定稿/弃用）、用在哪些训练集。
- 写清楚每个功能点，但不展开实现细节，实现看代码和提交说明。
