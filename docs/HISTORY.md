# 项目记录

记录两类事：**代码改动**、**训练 / 评测**。数据集每一版的内容和改动不写在这里，见 `docs/datasets/README.md`（索引）和 `docs/datasets/<场景>.md`；这里只记"训练用的数据集换成了哪一版、为什么"。

规则：
- 每次提交改动后，在「改动记录」对应日期下面最上方加一节；每次启动训练或评测、或者拿到结果后，在「训练 / 评测记录」里加一节或补全那一节。新的写在上面。
- 每个功能点至少讲清楚：**改了什么、为什么改、怎么开关（默认值）、怎么验证的 / 结果**。实现细节看代码和提交说明，不在这里展开。
- 时间一律是北京时间（2026 年）。commit 写短哈希，还没提交就写"未提交"，提交后补上。

模板：

```
#### <功能名>（<commit>）
- 改动：
- 原因：
- 开关 / 默认：
- 验证：
- 实验效果：（没出来先写"待补"，出结果后补上）
```

```
#### <run 名>（<开始日期>，<机器> GPU<n>）
- 代码：<commit>（worktree 路径）；数据：<ACP_DATASET>；开关：<ACP_*>；迭代：<S1/S2/S3>
- 验证什么：
- 结果：
- 结论 / 后续：
- 产物：服务器 <路径>；本地 logs/eval/<目录>
```

---

## 一、改动记录

### 2026-12-14

#### Stage 3 梅花桩：左右交替两列，替换 double_stones（dfd6362）
- 改动：新地形 `stepping_stones` 放在 `double_stones` 原来的位置，进入竞技场；`build_double_stones` 删掉。布局和 G1 分支 `acp_origin_reconstruct_g1` 的 a9252d9 一样，石块尺寸按 RP1 数据取。左右交替两列，第一块在左还是右随机；两列中心距 U(0.24, 0.32) m，两列之间至少留 2 cm。L0→L9：平均步距 0.20→0.50 m；石块 0.30×0.24→0.25×0.18 m（沿前进方向×横向）；石块数 5（L0–3）/ 6（L4–6）/ 7（L7–9）；每块横向扰动 0→±0.03 m；顶面 L0–6 和地面齐平，L7–9 U(±0.03) m。步距模式（`stone_steps`）：L0–2 等距；L3–5 加逐渐变小 / 变大；L6–9 再加长短交替、中间最长。出生点和目标在两列中线上（±0.05 m）。
- 原因：用户 12-14：梅花桩排成一条线时容易和梁混淆，要按 Stage 2 数据设计。RP1 旧的 double_stones 是左右并排成对的 0.30 m 方石，和数据不一样。`sets/rp1_main/v24` 的 37 条梅花桩片段（`acp_motions_rp1_stepstones_v13`，AMASS KIT / EKUT）都是左右交替：离骨盆路线 |偏移| p25–p75 0.07–0.15 m；石块 0.25×0.18 m；步距中位 0.37 m（p25–p95 0.21–0.51）；每条 6–9 块；石块顶面比平台高 0.02–0.12 m（这里没有照搬，按用户要求齐平，L7–9 ±0.03 m）。
- 开关 / 默认：没有开关。之前 eval_goal 的 double_stones 成绩没有对应的新地形可比。
- 验证：`check_goal_terrains` OK；俯视预览在本地 `logs/terrain_preview/stepping_stones_staggered_rp1_20261214.png`。
- 实验效果：待补。

### 2026-12-07

#### 删掉共享区全部临时 worktree；worktree 规则
- 原因：盘点出共享区 11 台机器上有 50 个临时 worktree / 额外 checkout（InstinctMJ 约 43 个、I-supermimic 7 个）：每条长训练建一个，跑完没删，`deploy.sh` 换机器时又复制到好几台。用户要求全部删掉，并要求以后**不在临时 worktree 上提交代码**。
- 删前查过：没有进程在用；3 个有没提交的改动（4090-48-1 `InstinctMJ-gpolicy` 抓握力早期 WIP 14 个文件，`InstinctMJ-parkour-rp1` 把 `nconmax/njmax/contact_sensor_maxmatch` 调大的临时改动，5090D-17 `InstinctMJ-labelfix` 的手部接触参数——这个主线已有）；固定的提交 4429f9f、ffc9aa9、59003b2 远端只有改写后的版本（afbfa12、8d4a2c9、147ac70），I-supermimic 的 155cc9f、5dd444c 远端没有（只剩 4090-9 本地仓库）；4090-48-1 `InstinctMJ-gripsoft-term/logs` 里有 run `rp1AcpTrackV1_gripsoft_term_ladderonly_long`（2.5 G）。用户知情后决定全部删，没有留副本。
- 删除：`git worktree remove --force`（clone 直接删），再 `git worktree prune`。保留各机器主仓库 `~/InstinctMJ` / `~/I-supermimic` / `~/IBFM_ACP`。5090D-17 `work/InstinctMJ-g1`（G1 分支副本，51570ea，远端有，没有改动、`logs/` 为空）用户随后也让删了，`/data/miku/work/` 现在为空；G1 分支以后在本机改、push，要训练时再建 run worktree。删后各机器再扫一遍，剩 0 个。
- 规则（上级 `AGENTS.md`「worktree」、5090D-17 `/data/miku/AGENTS.md` 第 5 节、`/home/miku/AGENTS.md`）：只有跨多个阶段的长训练才建 `/data/miku/work/<项目>-<run 名>`，固定在已 push 的提交、提交号写进训练记录；永远不在临时 worktree 里改代码或提交；run 结束拉回结果就删。`mds check` 新增一项：列出没有进程在用的 worktree。
- 还没处理：各机器主仓库 `~/InstinctMJ` 多数还在旧分支 `acp-scan-soft`（4090-1/2/3/4/12/15/48-1/48-4 等），放到清理其他机器那一步。

#### 5090D-17 命名统一：组件按 `<地形>_<来源>`，原始数据 / runs / scratch 改名归位
- 原因：用户觉得命名还乱（组件名有的带来源有的不带、来源词不一致；raw_datasets、runs、scratch 从没统一过）。用户定的规则：组件 `<地形>_<来源>`，来源写原始数据来源（同事给的也不写同事名字），只用于实验数据集；原始数据 `<来源>_<内容>[_<机器人>]_<下载日期>`；新数据库条目 `miku_<编号>_<内容>_<机器人>`；`rp1_parkour` 不拆（删减也是迭代）；混合来源的现有版本名字里把来源都写上，下次改这个地形时按来源拆。
- 改动（新旧对照见 `docs/datasets/README.md`「其他位置的改名」）：
  - `mds rename`（新命令，`fleet/server_tools/mds`）：整个系列在所有区一起改名，同时改 MANIFEST、`VERSION.md`、各训练集 `compose.yaml` 里的组件名；内容哈希不变。9 个组件改名（`stepstones_amass`、`ladder_boneseed`、`beam_amass`、`beam_amass_w30`、`beamwalk_amass`、`vault_hhtools`、`vault_parc_hhtools`、`climb_php_omniretarget_parc_hhtools`、`getup_boneseed`）。yzq 那几个的原始来源在 4090-16 `PartyMimic` 的 `source.json` / `groups.json` 里查到（只读）。
  - 原始数据 15 个改名，每个写了 `SOURCE.md`（来源、旧名、是谁给的）；`boneseed_soma_rp1_50hz` 进数据库成 `miku_lib/miku_03_boneseed_soma_rp1`；`amass-smplh-kit_rp1_stairs` 和 `pm_vault*` 是我们的中间产物，移到 `runs/instinctmj/retarget/`；`rp1_ladder_mixamo_v1_fix` 删了（用户要求）。
  - `runs/instinctmj/` 顶层只剩 `instinct_rl/`、`retarget/<地形>_<来源>/`、`eval/`、`debug/<日期>_<名字>/`、`launch/`；`instinct_rl/` 里 12 个 smoke / dbg 实验和 `runs/acp_rp1_scratch` 移到 `debug/`，正式训练不动。
  - `scratch/` 全部加日期前缀；`scratch/20261207_g1_ladder` 里 9 个 `*backup*` 目录删了（用户要求；之前我说成 8 个，实际 9 个）；`zfix` 里的 worktree 用 `git worktree repair` 修好了路径（它有一处没提交的 `label_contacts.py` 改动，没动）。
  - 代码默认路径：`ladder/build_group.sh`、`top_stair.py`、`top_synth.py`（soma 库 → `miku_03_boneseed_soma_rp1`）、`amass_stairs/render_stairs.sh`（→ `retarget/stairs_amass`）、`select_straight_walks.py`（→ `raw_datasets/amass_kit_smplh_20261020/KIT`）。说明文字里提到的旧数据集名没改。
  - 规则同步写进上级 `AGENTS.md`「数据集版本」和服务器上的 `/data/miku/{README,AGENTS}.md`。
- 验证：改名前 dry-run 列全部 70 项移动、10 项删除，没有冲突和缺失；改名前记下全部 3032 条软链，改名后按新位置重指 1171 条、组件改名影响的 68 条另外重指（日志 `scratch/20261207_ds_migrate/relayout2_applied.tsv`、`relink_parts_applied.tsv`），之后全机坏链 0；`mds check` 46 个版本 0 个问题；改过默认路径的脚本 `bash -n` / `py_compile` 通过，新路径在服务器上都存在；`mds rename` 先在临时目录测了改名链（beam_amass → beamwalk_amass 再 beam_kit → beam_amass）、不存在的系列和目标已存在两种拒绝情况。
- 实验效果：不影响训练（训练集 `sets/` 名字和内容都没变，`MOTION_FOLDER` 不用改）。

#### 5090D-17：删掉旧 datasets/instinctmj/acp；草稿 rp1_parkour/v3 删两条缺文件的动作；新旧名对照
- 原因：代码和工具都改读新布局之后，用户同意删除旧的 `acp/`（102 项）；`mds check` 发现草稿 `_drafts/sets/rp1_parkour/v3`（原 `parkour_rp1_v1_train`）引用两条 G1 包里已删的动作，用户要求删掉这两条。
- 删除前：
  - `runs/instinctmj/eval/data_fix_start` 里 1802 条软链、`scratch/zfix/vaulting_only_root` 里 2 条原来指向 `acp/`，改指新布局里同一个文件（对照 `5090D-17:/data/miku/scratch/20261207_ds_migrate/relink_applied.tsv`，可照着还原）。
  - beam 两个源批次的 `_backup_raw_v1`（76 个文件）/ `_backup_raw_rp1_v1`（72 个）是 README 里写明要留的收窄前原始重定向输出，迁移时被当成备份跳过了；补硬链接到 `runs/instinctmj/retarget/beam_amass/<批次>/`。
  - 逐文件查了只存在于 `acp/` 的内容（硬链接数为 1）：17 个旧压缩包（约 430 MB，里面是旧目录名）、4 个 `.bak`、`instinctmj_parkour_rp1_train` 删 ladder_60 之前的 `metadata.yaml`；其余都在新布局里（硬链接，或草稿的完整副本）。用户同意这些一起删。
- 删除：`rm -rf /data/miku/datasets/instinctmj/acp`。之后全机没有坏链，`/data` 用量不变（99 G），`datasets/instinctmj/` 只剩 `parts/ sets/ _drafts/ _archive/ MANIFEST.tsv`。
- 草稿 v3：`metadata.yaml` 删掉 `ladder_60__variety_tilt4_115010`、`stairs_slip_R_001__A300` 和它们独用的地形 29、795（文件早就不在），842 → 840 条、798 → 796 个地形；`num_clips` 原来写 863（过期）改成 840。改前用 `mds snap` 留了快照，验证后删掉。改后 yaml 能读、所有引用的文件都在；`mds check` 46 个版本 0 个问题。
- 文档：`docs/datasets/README.md` 加「12-07 新布局」一节和 46 个版本的新旧名对照表。
- 实验效果：不影响训练（v24 没变）。

#### 数据集版本工具：mds、ds_guard、launch.sh / fleet_guard 规则；发布区和退役区设只读
- 原因：用户批准的数据集版本规则（发布只读、草稿区、退役区保留数据、快照 ≤ 3 天、构建脚本防误用）要有工具执行，不能靠记得。规则写进了上级 `AGENTS.md`「数据集版本」。
- 改动：
  - `fleet/server_tools/mds`（装到每台服务器 `/data/miku/tools/mds`，`~/bin/mds`，`deploy.sh` 发现版本不一致时自动重装）：`new`（完整复制成草稿，写 `VERSION.md` / `REVIEW.md`）、`publish`（移到发布区、只读、写 MANIFEST；metadata 引用的文件缺失、有备份文件、软链离开版本时拒绝）、`archive`（移到 `_archive/`、写退役原因）、`lock` / `unlock`、`snap save/ls/rm`、`check [--hash]`、`ls`。
  - `src/instinct_mj/scripts/acp/builds/ds_guard.py`（+ README）：一次性构建脚本开头 `begin`、结尾 `end`；target 不在 `_drafts/`、已经跑过（`_build/DONE`）、parent 对不上时拒绝；写 `_build/BUILD.md`（命令行、脚本 commit、parent 和它 metadata 的 sha256），冻结一份去掉执行位的脚本。
  - `fleet/launch.sh`：train 模式命令里有 `_drafts/`、`_archive/`、`ACP_ALLOW_DRAFT` 就拒绝；debug / eval 自动 `export ACP_ALLOW_DRAFT=1`。
  - `~/.claude/hooks/fleet_guard.py` 新规则 `dataset-lock`：拦 `mds unlock`，以及对 `parts/`、`sets/`、`_archive/` 的 `rm`、`mv`、加写权限的 `chmod`、写入重定向、`cp` / `rsync` / `ln` 目标等。
  - 5090D-17：发布区和退役区全部 38 个版本 `mds lock`（只读；硬链接共用的 inode 也让旧 `acp/` 和 miku_lib 里的同一批文件变成只读）。
- 开关 / 默认：都默认生效；`ACP_ALLOW_DRAFT=1` 放行草稿和退役版本；`mds unlock` 要用户同意（`# guard-ok`）。
- 验证：
  - `mds` 在 5090D-17 的临时目录跑完整流程：new（重复、非法 id 被拒）→ snap → 草稿可改、发布版本写入被拒（Permission denied）→ check → publish（metadata 缺文件时被拒）→ archive → `check --hash` 发现篡改。`ds_guard` 四种拒绝情况（target 在发布区、parent 不存在、parent 对不上、跑过一次）和正常 begin / end 都测了。
  - `launch.sh`：train 模式带草稿路径被拒；debug 模式任务里 `ACP_ALLOW_DRAFT=1`。fleet_guard 对 12 条命令的判断符合预期（删 / 改发布区、退役区被拦，删旧 `acp/`、删草稿、`chmod a-w`、`mds publish`、读文件放行），历史命令回归（11679 条）没有误拦。
  - 真实数据 `mds check`：46 个版本，除了旧 `acp/` 里 6 个备份文件（随旧目录删），只剩一个真问题：草稿 `_drafts/sets/rp1_parkour/v3`（原 `parkour_rp1_v1_train`）的 metadata 还引用 `ladder_60__variety_tilt4_115010`、`stairs_slip_R_001__A300` 两条已删的动作和地形 64、1074。
  - 只读之后再跑一次 30 轮冒烟（5090D-17 GPU0，debug）：720 条动作照常加载、跑完，训练不往数据集里写；冒烟 run 目录删了。
- 实验效果：不影响训练（数据不变）。
- 还没做：`mds compose`（由 `compose.yaml` 生成训练集）、`deploy.sh` 按新布局部署、其他机器、删旧 `acp/`。`fleet/` 和 `AGENTS.md` 不在 git 里，这些改动只在本机。

#### 数据集新布局：代码改读新路径，训练拒绝草稿和退役版本（8214dcd；G1 分支 51570ea）
- 原因：5090D-17 的数据集按用户批准的新规则（`datasets/instinctmj/{parts,sets,_drafts,_archive}`，每个版本一层目录）用硬链接并排建好了，代码要先改读新路径，旧的 `acp/` 才能删；另外要保证正式训练不会误读草稿或退役版本。
- 改动：
  - rp1 默认 `MOTION_FOLDER` = `~/Datasets/sets/rp1_main/v24`（= 旧 `..._amassstairs_v24`，同一批文件）。G1 分支 `acp_origin_reconstruct_g1` 的 = `~/Datasets/sets/g1_main/v2`（= 旧 `acp_origin_reconstruct_g1_v2`）。
  - 新增 `tasks/acp/dataset_zone.check_dataset_zone`：G1 / RP1 ACP 配置的 `motion_folder()` 取到的数据集路径（跟随软链）落在 `_drafts/` 或 `_archive/` 下就报错。G1 分支没加这个检查。
  - `record_rollouts --out-root` 默认从 `~/Datasets/acp/rollouts` 改成 `~/InstinctMJ/logs/rollouts`（产出不放 datasets）。
- 开关 / 默认：默认拒绝；`ACP_ALLOW_DRAFT=1` 放行（调试、评测，或在原数据上评测旧 checkpoint）。`launch.sh` 的 debug / eval 模式自动设这个变量的改动还没做。
- 验证：5090D-17 上 `check_dataset_zone` 对 `sets/`、`parts/`、平铺旧路径放行，对 `_drafts/`、`_archive/`（包括经过 `~/Datasets` 软链）报错，设了 `ACP_ALLOW_DRAFT=1` 都放行；`~/InstinctMJ` 拉到 8214dcd 后配置 import 得到新路径、读到 720 条；`ACP_DATASET` 指向草稿 v26 时 import 报错。短训练冒烟：`launch.sh --mode debug 5090D-17 GPU0`，`Instinct-ACP-Track-RP1-v1`，256 env、30 轮，加载 720 条动作，`params/env.yaml` 记的路径是 `sets/rp1_main/v24`，30 轮正常跑完（前 500 轮只训世界模型，`pi nan` 和以前的冒烟一样）；冒烟的 run 目录随后删了。G1 分支：`work/InstinctMJ-g1` 拉到 51570ea，配置 import 得到 `sets/g1_main/v2`，295 条动作文件都在。
- 实验效果：不影响训练结果（数据文件不变）。
- 还没做：`mds` / `ds_guard` 工具、`launch.sh` / `fleet_guard` / `deploy.sh` 改动、其他机器、删旧 `acp/`、新旧名对照文档。`work/InstinctMJ-g1-s3`（固定在 39f3452）还读旧路径。

#### 删掉没拉回的 run 和 kneeClimbStep1；v25 定稿
- 原因：整理数据管理（会话「数据管理建议」）时盘点出 4090-48-1 / 4090-48-4 上一批没拉回 5090D-17 的 run，用户决定直接删；`20251116_50cm_kneeClimbStep1`（上游 supermimic-v0.1 的 G1 示例数据，perceptive shadowing 的默认 `MOTION_FOLDER`，我们从没用它训练过）用户决定删掉。v25 用户定为定稿。
- 删掉的 run（没有副本）：
  - 4090-48-1：`work/InstinctMJ-gripsoft-term/logs/instinct_rl/` 下 gripsoft_term_v24 cdist / nocdist 的 Track、Stage 2、Stage 3（6 个，约 18 G）；`work/InstinctMJ-armfree` 的 `rp1AcpStage3V1_smoke_armfree`；`work/InstinctMJ-parkour-rp1` 和 `runs/instinctmj/instinct_rl/` 里的 `parkour_rp1_s1_nograsp`（12-05 23:04、12-06 00:45 两次）。同一 worktree 里的 `rp1AcpTrackV1_gripsoft_term_ladderonly_long`（2.5 G）不在清单里，没动。
  - 4090-48-4：`work/InstinctMJ-progress-run`（progress_v24 cdist / nocdist）、`work/InstinctMJ-progress-g1`（progressg1_v24 cdist / nocdist）、`runs/ckpt/gripsoft_term_v24_s2`。
  - 5090D-17 上 `rp1AcpStage3V1_gripsoft_term_v24_*`、`parkour_rp1_s1_nograsp/2026-12-05_14-50-57_*` 这几份早先拉回的不受影响。
- kneeClimbStep1：删了 5090D-17 `miku_lib/raw_datasets/20251116_50cm_kneeClimbStep1.zip`（连同 `SHA256SUMS` 里那一行）和 4090-1 / 4 / 9 / 12 / 15、4090-48-1 / 2 / 4 上的 `/data/miku/datasets/20251116_50cm_kneeClimbStep1`。`fleet/projects/InstinctMJ.conf` 的 `DATASETS` 去掉这一项（之前指向不存在的目录）。`perceptive_shadowing_cfg.py` 的默认 `MOTION_FOLDER` 是上游设置，没改，要跑 perceptive 任务得另外准备数据。
- v25 定稿：见 `docs/datasets/training_mix.md`。
- 验证：删前确认这些目录没有进程在用、没有任务在跑；删后各目录 `ls` 为空，8 台机器上 `20251116*` 都是 0 项。4090-48-4 的 `/data` 删后仍是 100%（剩 3.5 G，我们只占 16 G，主要是 env 9.2 G 和 datasets 4.9 G），要用这台机器前得先清。

#### 5090D-17：清理 datasets/instinctmj/acp 的历代版本
- 原因：用户要求 datasets 下只留训练数据和定稿版本。
- 删掉的（87 项，4.3 G）：没定稿的合并集 v1–v7、v9、v12、v17–v22 及其 `_train`/`_holdout`/`_pits`，v23 的切分变体，`v25__prev`（坏链），加 amass_stairs 之前的 6 个旧合并集；弃用或被取代、且不被保留合并集引用的来源版本（`rp1_50hz`、`rp1_smoke`、`beam_smoke_v0`、`beam_v1/v4`、`amass_stairs_v1`、`ladder_v3/v4`、`ladder_mixamo_v1`、`lafan_v1/v2/v5`、`stepstones_v5/v8/v9/v11`、`vault_yzq_v1`、`exp_v16_*`）；`acp/acp` 自指软链。外层删 `amass-smplh-kit_rp1_slope` 和 v8、`lafan1_g1_unitree` 两条兼容软链，`amass-smplh-kit_rp1_stairs` 搬到 `miku_lib/raw_datasets/`。
- 保留：v8、v10、v11、v13–v16、v23、v24、v24_pits、v25 和它们软链到的全部来源版本，其他定稿来源版本，G1 分支数据，`parkour_rp1_v1_train`（用户要求保留）。
- 留底：无。删的目录里非 npz 的小文件（322 个，build 脚本 / metadata / README）先打过包，随后用户要求把包也删了；所以这些版本的构建脚本和 metadata 也不在了，用这些版本训练的旧 checkpoint 没法再在原数据上评测。
- 验证：删前扫了全机 5.7 万条软链，保留的东西都不指向删除清单；删后全机 0 条坏链（原来 `v25__prev` 的 2 条也没了）；v24 / v24_pits（1618 个 npz）、v25（1294）、v16（1190）、v8（1914）、`acp_origin_reconstruct_g1_v2`（590）、`instinctmj_parkour_rp1_train` / `parkour_rp1_v1_train`（1722）都能完整读到。`datasets/` 6.2 G → 1.8 G。

#### 5090D-17：清理 work/ 和 vault_contacts_backup_20261207
- 原因：用户要求清理 `/data/miku` 顶层，只留在用的东西。
- 删掉的：
  - `vault_contacts_backup_20261207/`：83d5575 修手部接触之前 vault_yzq_full_v1 的 41 个 `.contacts.npz`，删掉后没法再回到修之前的标注。
  - `work/` 里 21 个旧 worktree：从 5090D-4 拷来的，git 链接已经断了。删前逐个把 `src/` 和已 push 的提交对过：18 个完全一致；climb、vault 只多一个 meshes 资源软链；parkour-rp1 有一处没提交的改动（`acp_env_cfg.py` 的 nconmax/njmax/contact_sensor_maxmatch 128/700/128 → 256/1024/256，只在 12-05 启动就 OOM 的 `parkour_rp1_s1_nograsp` 里用过），一起丢掉。
  - 诊断脚本和中间产物：stage3_diag（149 M mjb）、s1_analysis、sspit、rp1_stairs_getup_v1、terrain_coverage、tb_monitor、lafanobst，以及 start_*/restart_*.sh。
  - `InstinctMJ-g1`、`InstinctMJ-g1-s3` 里的 pipe_smoke 日志（1.3 G）。
- 保留：`InstinctMJ-g1`、`InstinctMJ-g1-s3`（G1 分支在用，39f3452 已 push）。`v16build`–`v23build` 的构建脚本训练集目录里本来就有一样的副本；只在 `work/` 里的 v17 `summary.py`、`glitch_ladder_mixamo.yaml`、`src_renamed/` 和 v18 `build_v18.log` 先放进对应训练集目录再删。`docs/datasets/` 里的路径引用跟着改。
- 验证：删前确认没有进程在用；删后 `work/` 4.0 G → 143 M，`/data` 107 G → 103 G，`git worktree list` 正常，坏链还是那 2 条老的。

#### 5090D-17：删掉 from_5090D-2、from_5090D-3
- 原因：两份副本里的 datasets 和 runs 已经并进新布局（见下面「from_5090D-2/3 … 并进」一节），用户决定剩下只在 `from_*` 里的东西也不要了，整个删掉。
- 删掉的独有内容：`ext/` 的 motionbricks（7.6 G，含下载的模型）和 human-humanoid-tools 上游副本（6.1 G）；`work/InstinctMJ-gpolicy/logs` 里的 3 个 smoke_pipe 训练（350 M）；`home/`、`work/` 下的分析产物和临时脚本（ctt_*、s1_analysis、stage3_diag、terrain_coverage、v16build–v23build、drift_probe、evalvid 等）。代码没有丢：所有 worktree 和仓库的 HEAD 都是已经 push 的提交（本地仓库都能找到；hhtools rp1-fixes 在 origin），工作区的改动只有 MUJOCO_LOG.TXT 这类日志。
- 验证：删前确认没有进程在用、`from_*` 以外没有软链指向它们；删后 `/data` 162 G → 107 G。全机还剩 2 条坏链（v25__prev 的两条老坏链）；`acp_rp1_work` 下的几条坏链跟着 694a925 的清理一起没了。

#### 5090D-17 清理：soma 库移进 miku_lib，删掉工作目录和非定稿梯子数据
- 原因：用户要求整理 `datasets/instinctmj/`，只留训练用的数据和定稿版本；原始重定向库归到 `miku_lib/raw_datasets`。
- 服务器上的改动（5090D-17，16:50 左右）：
  - `rp1_soma_uniform_seed_nomirror_50hz/` + `.tar.zst` + `.sha256` 移到 `miku_lib/raw_datasets/boneseed_soma_rp1_50hz/`，新写 `README.md`（来源、npz 格式、66,971 段、用在哪些数据集）。
  - 删除：`_excluded/`（11-27 从 soma 库剔除的 4,448 段 injured / toxic_gas，清单留在库里的 `EXCLUDED.txt`）、`acp_rp1_work/`（各流水线中间产物，含上一节刚从 `from_5090D-2/3` 复制进来的 amass_stairs_oldcsv、ladder_boneseed、stepstones_* 等；`from_*` 里的原件没动）、`20251116_50cm_kneeClimbStep1/`（原版 G1 示例，`miku_lib/raw_datasets/` 还有 zip）、梯子非定稿成品 `rp1_ladder_lean*`、`rp1_ladder_top_*`（含 `_v2`、`_v3` 和压缩包，共 112 M）。梯子只留定稿的 `rp1_ladder_stair_{lean20,lean25,lean30,lean25_s08}`（ladder_v5）。家目录的 `~/acp_rp1_scratch`、`~/work_dirty_20261206` 也删了。
  - 删前查过：`/data/miku` 和 `~` 下（不含 `from_*`）没有软链指向这些目录；删后坏链还是那 2 条老的（v25__prev 的相对链）。
- 仓库改动：`ladder/build_group.sh`（SRC、WALK）、`top_stair.py`（`--walk`）、`top_synth.py`（REF_DEFAULT）的 soma 库默认路径改到新位置。`acp_rp1_work/...` 的默认工作目录没改，脚本运行时会重新建。
- 开关 / 默认：无开关。
- 验证：移动后 tar.zst `sha256sum -c` OK，目录和压缩包里都是 66,971 个 npz；新默认路径在服务器上存在（`230323/`、`220713/walk_forward_stop_003__A024.npz`）；`bash -n` / `py_compile` 通过。
- 实验效果：不影响训练（训练集 `acp/` 没动）。

#### 5090D-17：from_5090D-2/3 里本机没有的数据和 runs 并进按项目分的目录
- 原因：两份 `from_*`（5090D-2、5090D-3 交出前拷回来的完整副本）里有本机没有的数据集、重定向产物和训练 run，并进新布局后各类数据只需要在一个地方找。
- 做法（`/data/miku/scratch/relayout_17/` 的 `inventory.py` → `compare.py` → `merge.py`）：
  - 先逐项列出在新布局下的位置，再逐文件比对内容（md5，软链按新布局解析）。结果：155 项本机已有且内容一致，跳过；2 项本机是 12-07 修过接触标注的新版本（`acp_motions_rp1_vault_yzq_full_v1` 的 5090D-2 版和今天的 `vault_contacts_backup_20261207` 一致；`parkour_rp1_v1`），跳过；88 项复制；8 项（diag_ladder、vault_yzq、stepstones_rp1、eval、acp_rp1_work/ladder 和两个 run 目录）只补本机缺的文件，已有的不覆盖。
  - 落点：`acp/`、`acp_rp1_work/` → `datasets/instinctmj/`；`raw/` 和 5090D-3 的 `amass-smplh-kit`、`amass_beam`、`amass_ladder`、`amass_stepstones`、`cimi4d_xmu`（原始动捕）→ `miku_lib/raw_datasets/`；`amass-smplh-kit_rp1_{stairs,slope}_videos` → 对应数据集的 `renders/`；`runs/<X>` → `runs/instinctmj/<X>`；各机器的 `runs/launch` → `runs/instinctmj/launch_<机器>`（不放进 `runs/launch`，免得 fleet 扫描把旧 pid 当成本机任务）。
  - 同名但内容不同的保留两份：5090D-3 的 `acp_motions_rp1_ladder_v3`（14 段 Mixamo，和本机的 ladder_mixamo_v1 不完全一致）→ `acp_motions_rp1_ladder_v3__5090D-3`；`pipelines/rp1_acp_v15_zterm_s1`、`rp1_acp_v16_unify_s1` 的 5090D-3 版 → 加 `__5090D-3` 后缀。
  - 复制过来的 1037 个绝对路径软链改指新布局（对照在 `merge_relink.tsv`）。`from_*` 本身没动，`home/`、`work/`、`ext/` 只在 `from_*` 里。
- 验证：复制后的 54,290 个文件和源端逐个 md5 一致；本机新增 7 条坏链（`acp_rp1_work/lafan/getup_src` 指 5090D-3 的 `~/IBFM_ACP`），在源端本来就是坏的；`/data` 用量 139 G → 162 G。上一节说的三个只在 `from_5090D-3` 里的脚本默认路径现在都在了。
- 实验效果：不影响训练。

#### 5090D-17 数据和 runs 按项目分目录；脚本默认路径跟着改
- 原因：5090D-17 以后可能跑多个项目，用户要求 `datasets/`、`runs/` 按项目分；原始数据归到数据库 `miku_lib/raw_datasets`；`/data/miku/renders` 删掉，以后渲染直接放对应数据集目录的 `renders/`。
- 服务器上的改动（5090D-17，只换位置，内容不变）：
  - `datasets/` 下原来 68 项（`acp`、`acp_rp1_work`、`rp1_ladder_*`、`rp1_soma_*`、`_excluded` 等）全部移进 `datasets/instinctmj/`；`datasets/raw/` 的 13 项移进 `miku_lib/raw_datasets/`（之前已有 Unitree_G1_Parkour_Dataset，没有重名）。
  - `~/Datasets` 改指 `datasets/instinctmj`，所以 `MOTION_FOLDER`（`~/Datasets/acp/...`）不用改。53,753 个绝对路径软链（几乎都是合并训练集的 `motions/`/`terrains/`）由 `scratch/relayout_17/relink.py` 改指新位置，旧→新对照在 `scratch/relayout_17/relink_applied.tsv`，可以照着还原。`from_5090D-*` 不动（5090D-2 那份还在传）。
  - `runs/diag_ladder`、`pen_videos_v14`、`stepstones_rp1`、`vault_yzq` 移进 `runs/instinctmj/`；`runs/launch`（launch.sh 日志，各机器 scan_remote.sh 都读）和 `runs/acp_rp1_scratch` 不动。
  - 数据集 README / FIX_NOTES 里写的旧路径没改（是生成时的记录，改了要重新打包）。
- 仓库改动：`scripts/acp/ladder/*`、`scripts/acp/amass_stairs/*` 共 20 个脚本里写死的 `/data/miku/datasets/...` 默认值改成 `/data/miku/datasets/instinctmj/...`，`render_stairs.sh` 的输出改成 `runs/instinctmj/amass_stairs_rp1`；CLAUDE.md、`docs/datasets/` 里的路径同步改。仓库外：AGENTS.md「数据放在哪里」「存储与磁盘」写了新布局，fleet `common.sh` 的 `DATA_DIR` 改成 `datasets/instinctmj`（deploy.sh 源端本来就按 `readlink -f ~/Datasets` 找，其他机器仍是平铺布局）。
- 开关 / 默认：无开关。
- 验证：搬前搬后全机（不含 `from_*`）坏链一样，是同样 5 条老坏链（v25__prev 两条相对链、glb3 三条指 /mnt/5090D-4）；剩下没改指的 `/data/miku/datasets/` 链为 0。v24 训练集通过 `~/Datasets` 能读到 1618 条 motion，`motions/`+`terrains/` 共 2888 个文件，没有坏链。改过的脚本 `bash -n` / `py_compile` 通过，默认路径在服务器上都在。只有 `acp_rp1_work/amass_stairs_oldcsv`、`ladder_boneseed`、`runs/amass_stairs_rp1` 例外：这三个本来就只在 `from_5090D-3/` 里，这次没有搬。
- 实验效果：不影响训练（只换路径）。

#### vaulting 手部接触第三条规则：滑动速度阈值对手放宽（0de0be4）；剩下 16 个通道所在的 14 条 clip 从训练子集删除
- 原因：83d5575（D_ON_HAND/D_OFF_HAND）修完后，`parkour_rp1_v1` vaulting 类（140 条、280 个手部通道）里还有 78 个原本全零的手部通道没恢复；对着 G1 原始标注核对，62 个是真的 `never_close`，16 个是 G1 有标但我们没标。这 16 个里又分两类：大部分是 rp1 重定向后手离箱子 3.98-9.69cm（距离阈值救不到）；少数（如 00199）是手全程速度都 ≥ `V_MAX=0.5m/s`（论文给脚定的滑移速度，没为手调过），一帧静止帧都没有、又没有全程贴在 `d_touch` 内，被当成"掠过/拖拽"整段丢弃——这是和距离、时长都不同的第三类问题。
- 改动：
  - `label_contacts.py`：新增 `V_MAX_HAND=1.0 m/s`（只对手生效，`contact_segments()` 的 `v_max` 参数改成支持按 body 传数组，和 `d_on`/`d_off`/`d_touch` 一样）。对着 G1 标注扫了 0.5-3.0：1.0 时恢复 23 个真实漏标（1.5 以上恢复数封顶在 25），只多 2 个 G1 没参照的新通道（1.0 以上变成 5-6 个），取 1.0 这个保守值。
  - `instinctmj_parkour_rp1_train`（`5090D-17:/data/miku/datasets/acp/instinctmj_parkour_rp1_train`）：三次修复（a5bda4e+83d5575+0de0be4）之后仍然"该标没标"的 16 个手部通道，对应 14 条 vaulting clip，用户决定直接从训练子集删除，不再继续调阈值；只删这个训练子集，不动 `instinctmj_parkour_rp1`/`parkour_rp1_v1` 本身。详情见 `docs/datasets/g1_parkour.md`「instinctmj_parkour_rp1_train」节。
- 开关 / 默认：`V_MAX_HAND` 无环境变量开关，`finish()` 固定按 `hand` 掩码传。数据集删除无代码开关，`drop_4.py` 同款脚本改 `metadata.yaml`。
- 验证（5090D-17，同一个独立 worktree `/data/miku/scratch/zfix/InstinctMJ-labelfix`）：
  - 真实 `ContactLabeler.label()` 跑了 vaulting 全部 140 条，`extract()` 和非手部位仍逐帧和线上数据集一致（scope 没扩散）；177 个原本全零的手部通道里 99 个恢复（新增 672 帧，比只有 D_ON_HAND 时的 74 个多 25 个）。
  - 全量 280 个手部通道（140×2）对着 G1 原始标注做的通道级 + 帧级对拍（放宽前 → 放宽后）：
    - 通道级"该标没标"：110 → 16（降 85%）；"标了但 G1 没有"：6 → 11（看过的都在 G1 对比 min_dist ≤ 0.18cm，像是 G1 自己标漏的，不是误标）。
    - 帧级（以 G1 为参照）：recall 51.4% → 79.5%；precision 64.2% → 58.2%（阈值放宽后每段接触头尾多标出几帧 G1 没标的边界帧）。
  - 渐进测试表明继续放宽（`D_ON_HAND`/`V_MAX_HAND` 再加大）边际收益很小、误标风险上升更快，故未继续往下调。
  - 数据集删除：脚本自带一致性检查（`motion_files`/`terrains` 条数、`terrain_id` 引用闭包），删除后重新加载确认 14 条不在列表里、vaulting 计数 140→126。
  - 没做：`SUBSET.txt`/`README.md` 的统计没有同步更新。
- **部署（用户同意后，同一天）**：用 `label_contacts.py` 自带的 `main()`（`--dataset <只含 vaulting 140 条的临时 metadata.yaml，motions/terrains 软链回 parkour_rp1_v1> --overwrite --robot rp1`）真的重跑写回了 `parkour_rp1_v1/motions/*.contacts.npz`（`instinctmj_parkour_rp1`、`instinctmj_parkour_rp1_train` 的 `motions/` 都软链到这里，一并生效，没有另外单独处理）。部署前 140 条的 `contacts.npz` 备份在 `5090D-17:/data/miku/scratch/zfix/vaulting_contacts_backup_predeploy/`。验证：部署后 `find motions -newer <部署脚本>` 确认整个数据集里只有这 140 个文件被改过（没有重复之前的 scope 误伤）；和备份逐项对拍，`min_dist`（`extract()` 输出）和全部非手部位逐帧完全一致，手部结果和部署前的只读验证完全一致（99/177 恢复，新增 672 帧）。
- 实验效果：vaulting 手部接触通道级 recall 从 51.4% 提到 79.5%，已部署到真实数据集（`parkour_rp1_v1`/`instinctmj_parkour_rp1`/`instinctmj_parkour_rp1_train` 的 vaulting 类 contacts.npz 都是新标注）；剩余的 16 个真实缺口已通过删除对应 14 条 clip（只在 `_train` 子集）处理；训练效果待补（下次用这个训练子集跑 vaulting 相关训练时看是否还有 instability）。

#### 服务器分组调整：改属感知跑酷组，数据主副本放 5090D-17（fleet，不在本仓库；本仓库只改 CLAUDE.md）
- 改动：按 12-07 群公告（12-07 至 12-13）更新 `fleet/zones.txt`、`common.sh`、`pick.sh`、`launch.sh`、`fleet_guard` 和 `AGENTS.md`。本组改为感知跑酷组，只有 5090D-17（公告叫 5090-17）；5090D-2～5、Pro6000D-2～4、H20-3、H20-96-1、H200 归 WAM，5090D-6、Pro6000D-1 归李嘉，H20-4 归张永琦，H20-1/2、H20-96-2～4（公告写"其他组"）按锁定处理；共享区是 4090-1～16（含 10、13）、4090-48-1～6、5090D-1。数据集、要留的 checkpoint 和渲染的主副本从 5090D-4 改到 5090D-17（`DATA_ALIAS`），本文件 CLAUDE.md 的目录约定同步改了。
- 原因：服务器重新分组，今晚起 5090D-2～6 不再归我们用，原来放在 5090D-3/4 的主副本必须换地方。5090D-3/4 的数据 12-04～12-06 已经迁到 5090D-17；5090D-2 剩下的约 9G（datasets/acp、runs/instinctmj 等）今天拷到 5090D-17 `/data/miku/from_5090D-2/`。
- 开关 / 默认：本组机器平时合计最多 2 张卡；用户同意后 `FLEET_CARD_CAP=3|4` 放宽，最多 4 张。和别人共卡（任何 `shared/*` 卡）默认被 `launch.sh` 拒绝，用户同意后加 `FLEET_SHARE_OK=1`。`pick.sh` 先选本组没有别人进程的卡。fleet_guard 拦这两个变量。
- 验证：`zone_ok` 对 5090D-17 / 5090D-1 / 4090-10 放行，对 5090D-4 / H20-1 / 5090D-6 拒绝；fleet_guard 对 WAM 机器和 H20-96-2 上的 GPU 命令、两个新变量都拦，对 5090D-17、4090-10 放行；`pick.sh debug 5090D-17 4090-9` 在已占 2 卡时跳过 5090D-17 并提示上限，上限临时改成 4 时 debug 和 `train -n 2` 都先选 5090D-17。
- 实验效果：不涉及训练。

### 2026-12-06

#### vaulting 手部接触补全：D_ON_HAND 放宽 + render_replay 画出全部 9 个接触体（83d5575、620ec34）
- 原因：整理 v25 数据库的渲染预览（miku_01/acp_v25）时发现 vault 类很多视频没有手接触标注；查下来是两层问题：(1) `render_replay.py` 只在 `is_ladder` 时画手，vault 完全不画，之后数据集还会加膝盖蹬地等接触，这个按地形类型开关的做法不是长久之计；(2) a5bda4e 修完时长/拖拽规则后 vaulting 还有 131/177 个全零手接触通道没恢复，对着 G1 原始标注核对发现是重定向后手离箱子有几厘米差距（retargeting reach shortfall），不是标注阈值问题。
- 改动：
  - `label_contacts.py`：手部单独加 `D_ON_HAND=0.05`/`D_OFF_HAND=0.06`（比通用 `d_on_body=0.015` 宽），只影响手，`d_touch` 不变；对着 G1 标注在 5cm 核对过（52/67 真实漏标恢复，另 5 个新发现看起来合理）。
  - `render_replay.py`：`FEET/HANDS` 之外补上 `KNEES/ELBOWS/PELVIS`，`limbs` 不再按 `is_ladder` 分支，固定画全部 9 个接触体（`limb_geoms` 补了 knee_link/elbow_link 的几何解析，pelvis 用 `pelvis_collision` 几何名直接取）；episode 模式的手部误差/力值文字去掉了 ladder 限制，常驻显示，力值文字补上肘部。
- 开关 / 默认：无新开关；`is_ladder` 只保留两处纯显示用途（镜头角度、"rung"/"block" 命名）。
- 验证：
  - `label_contacts.py` 在 4090-9 用真实流程（`--robot rp1 --overwrite`）跑了 vault 源数据集 `acp_motions_rp1_vault_yzq_full_v1` 全部 41 条：非手部位（膝/骨盆/脚/肘）41 条逐帧完全一致，手接触帧数 1543→1739（+196），82 个手接触通道（41×2）里 12 个从全零变有接触。改之前的原始 sidecar 备份在 5090D-17 `/data/miku/vault_contacts_backup_20261207/`。
  - `render_replay.py`：`python -m py_compile` 通过；在 4090-9 上实际渲染 `vault_pko002_rect_mid_01`（621 帧，22s）确认 knee/elbow/pelvis/hand 都能正常算出并画出来，右手 61 帧接触确认画出。
  - 用修好的两份脚本重渲了 v25 库预览里 vault 类全部 41 条（`miku_01/acp_v25/renders/vault/`），已同步回本机和 5090D-17。
- 实验效果：vault 预览视频现在能看到手（以及膝/肘/骨盆，若有接触）的标注；vault 数据集本身的手接触漏标从 131 个全零通道降到 119 个（恢复 12 个，不影响另外约 119 个真实 never_close）。注意：本次改动只在本地仓库 `acp_origin_reconstruct` 分支提交，还**未 push**（此环境没有 git 远程凭证，`git push` 报 "could not read Username"，需要用户本地/有凭证的机器上 push）；`render_replay.py` 的改动是否也要同步到 `acp_reconstruct` 分支（4090-9 实际运行的工作树当前是手改的临时文件，未提交到该分支）待用户决定。

#### vaulting 很多手部接触漏标：`min_duration_hand` 太长 + 全程滑动段被当成拖拽丢弃（a5bda4e）
- 原因：排查 `parkour_rp1_v1` 的 vaulting 类为什么很多 clip 的 `left_hand`/`right_hand` 全程没有一帧 `contact_flag`。用 G1 原始数据集自带的接触标注做交叉验证，排除了是重定向问题；拆出 124 条真的"手全程没够近"（`never_close`，不是 bug），剩下 53 条是 `label_contacts.py` 两条规则太严导致的误丢：
  - `MIN_DURATION_HAND` 原来 0.08 s（50 Hz 下 4 帧），但快速的 vault 推手撑地可以只贴 2 帧；G1 原始标注里这类短接触大多保留。
  - `contact_segments()` 里"一段接触里一帧静止帧都没有就整段当拖拽丢弃"的规则：手撑地推离时可能全程贴着表面滑动（`min_dist < d_touch`）、从没有慢到 `v_max` 以下，这仍然是受力的滑动接触，不是被拖过地板。
- 改动：`src/instinct_mj/scripts/acp/label_contacts.py`
  - `MIN_DURATION_HAND`: 0.08 → 0.04 s。
  - `contact_segments()` 新增 `allow_drag` 参数（按 body 可传数组），`finish()` 里用已有的 `hand` 掩码传入——**只对手生效**，脚/膝/骨盆/肘仍是原来的严格规则（没有静止帧的段一律丢）。第一版实现没有按 body 区分，在 vaulting 的一条 clip 上已经改动了一段脚接触，发现后改成了按 body 可选，提交前的脚/其余 body 校验已确认和线上数据集逐帧一致。
- 开关 / 默认：无新开关，`allow_drag` 不是环境变量，由 `finish()` 固定按身体部位传（手 True，其余 False）。
- 验证（5090D-17，`/data/miku/scratch/zfix/InstinctMJ-labelfix`，从 `origin/acp_origin_reconstruct` 新建的独立 worktree，装了 CPU 版 torch + `~/rp1_resources/acp_rp1` 共享模型文件；绕开了 `instinct_mj.rl` 包 `__init__` 里拉取的 mjlab/instinct_rl 依赖，用 `importlib` 直接加载 `robot_profile.py`/`planner.py` 两个纯数据模块）：
  - 真实 `ContactLabeler.label()`（完整 kinematics 重放 + 地形 BVH 查询，`robot="rp1"`）跑了 vaulting 全部 140 条 clip，和线上数据集逐项对拍：
    - `extract()` 的 `min_dist`（9 body × 每条 clip）和线上完全一致（最大差 0），确认这次改动没碰 `extract()`。
    - 非手部的 4 个 body（脚/膝/骨盆/肘）在全部 140 条 clip 上 `contact_flag` 逐帧完全一致，确认改动没有扩散到 scope 之外。
    - 手部：vaulting 里原本全零的 177 个 `left_hand`/`right_hand` 通道，46 个恢复出接触（新增 363 帧），131 个仍为零（`never_close`，不受影响）；另有 20 个原本已有部分接触的手部通道又新恢复出一些段。恢复的 46/177 和改动前纯 numpy 干跑（复用已存的 `min_dist`/`contact_speed`/`contact_normal_w` 重算 flag）的预测完全一致。
  - 没做：把新的 `contact_flag` 写回真实的 `contacts.npz`（这次验证只调用了 `label()` 比对，没有落盘）；跑 vaulting 之外其他类别（目前改动理论上只影响有手部接触的地形，范围待和用户确认后再推）。
- 实验效果：vaulting 类全零的手部通道从 177 降到 131（46 个恢复，占全零通道的 26%，不影响另外 124 个真实 `never_close` 通道），脚/膝/骨盆/肘零改变。是否推到全量数据集（其他有手部接触的地形类别）待用户决定。

#### 默认分支改成 `acp_origin_reconstruct`
- 原因：用户 12-06 要求以后的改动默认都在 `acp_origin_reconstruct`（不带抓握的分支）上做。
- 改动：`CLAUDE.md`「分支和提交」和 `AGENTS.md` 的分支检查从 `acp_reconstruct` 改成 `acp_origin_reconstruct`；`acp_reconstruct` 只在用户明确要求时才提交。仓库外的 fleet 配置同步：`fleet/repos.txt` 里新机器 clone 的分支 `acp-scan-soft` → `acp_origin_reconstruct`，`fleet/projects/InstinctMJ.conf` 的说明和 `Code/AGENTS.md` 的 InstinctMJ 分支说明一起改了（这几处原来还停在更早的 `acp-scan-soft`）。
- 开关 / 默认：无代码改动。
- 验证：grep 确认仓库和 fleet 里不再有把 `acp_reconstruct` / `acp-scan-soft` 当默认分支的说法（`memory` 和本文件里的历史记录保留原样）。

#### Stage 3 目标回合的机械功只算被标注的那一段（到 0.2 m 之前）（d7a861b；提交说明里的 f41b42d、a8ace1e 是本地重放前的哈希，对应 d7a861b、a90c6b5，换行修正在 dd7acb8）
- 原因：目标分区按质量淘汰（每个"地形类型 × 级别"分区存满 `planner_tile_capacity` 后，先删质量值 = 正机械功 / max(初始水平距离, 0.5 m) 最大的回合）。存进回放、做标注的只是第一次进入目标 0.2 m 之前的那一段（`Episode.segment`，`GOAL_TRUNCATE_DIST`），但 `EpisodeRecorder` 的 `work` 原来整回合累加：goal env 只因超时或摔倒结束，到了目标后会一直站到 15 s 超时，站立的正功也算进去。越早到的回合站得越久、质量值越大，反而越先被淘汰，和"保留又省力又成功的回合"相反；打分的范围和存进去的数据也对不上。
- 改动：`rl/acp/stage2.py` 的 `EpisodeRecorder.step`：`work` 只在 `near_idx < 0`（这一步之前还没进入 0.2 m）时累加。`near_idx` 在同一步里先更新，所以到达 0.2 m 的那一步和之后的站立都不算，正好是 `segment()` 的 `[:near_idx]`。只到过 0.2–0.5 m（也算成功、`near_idx` 一直是 −1）的回合整段存、整段算功，不变。参考 env 不算功，不变。
- 开关 / 默认：无开关，默认即新行为（统计口径的修正）。分区容量（2000）、淘汰和采样规则都没改。
- 验证（4090-48-4，`/data/miku/work/InstinctMJ-origin-s2work`，从 `origin/acp_origin_reconstruct` 20a9ffa 新建的 worktree，CPU）：
  - 单测（假数据，3 个 env × 12 步，每步功 1）：env 0 第 5 步进入 0.2 m 后站到第 11 步，新代码 `work` = 5 = 标注段长度；旧代码同一测试 `work` = 12，断言失败。env 1 只到 0.4 m：`work` = 12 = 整段。参考 env：0。下一回合 reset 后从 0 重新累加。`add_episodes` 正常入库（2 个 goal 回合，0 个被拒）。
  - `import instinct_mj.tasks` 和 `instinct_mj.rl.acp.stage3_runner` 通过（这也是 9a83d05 去掉抓握后第一次在服务器上真实 import 成功）。
  - 没做：Stage 3 训练冒烟（需要一个 24 维动作、不带抓握的 Stage 2 checkpoint），以及改动对目标分区内容 / 规划器的实际影响。
- 实验效果：待补（下次在这个分支上跑 Stage 3 时看 `goal_rejected` 比例和各分区的质量分布）。

#### 新建 `acp_origin_reconstruct` 分支，彻底移除手指/策略抓握（grasp/grip）功能（9a83d05）
- 原因：用户要求把 `acp_reconstruct` 分支里"有关抓握的配置和相关奖励"都删去，另建一个不含抓握机制的分支，`acp_reconstruct` 本身不动（两边都保留、都能 push 到 origin）。
- 改动：从 `acp_reconstruct` 的 tip 切出 `acp_origin_reconstruct`，在新分支上删掉整套抓握机制——外力抓握 `GraspCfg`、策略控制的 `PolicyGrasp`（`ACP_GRASP=policy`，当前默认）、DH116S 手指抓握 `FingerGrasp`，以及它们的配置开关（`ACP_GRASP`/`ACP_GRASP_BAR`/`ACP_GRASP_FORCE`/`ACP_GRASP_ENGAGE`/`ACP_GRASP_SOFT`/`ACP_GRIP_TAU`/`ACP_GRIP_EFFORT`）、奖励项（`track_grasp`、`grip_effort`）和世界模型里的接入（`rl/acp/grip.py` 的 `GripModel`、`grip_state`/`grasp_state` 观测）。
  - 整文件删除（专门为抓握写的代码，没有别的地方依赖）：`tasks/acp/grasp.py`、`rl/acp/grip.py`、`scripts/acp/build_rp1_dh116s.py`、`scripts/acp/{check_goal_grasp,check_policy_grasp,diag_wm_grasp,hand_reach_check}.py`、`scripts/acp/ladder/{finger_physics_test,grasp_trigger_rate,grasp_physics_test}.py`。
  - 改动但保留其余功能：`tasks/acp/{env,acp_env_cfg}.py`（`cfg.grasp` 字段和 `AcpRlEnv` 里构建/应用它的 hook）、`tasks/acp/config/rp1/{acp_tracking_cfg,acp_stage3_cfg}.py`（`rp1_grasp_cfg()` 和上面那些环境变量）、`tasks/acp/mdp/{observations,rewards,goal}.py`（`grip_state`/`grasp_state` 观测，`track_grasp`/`grip_effort` 奖励）、`assets/acp_rp1.py`（DH116S 手部 spec 构建函数）、`rl/acp/{config,motion,runner,stage3_mdp}.py`（去掉 `GripModel` 的 import 和构造；其余散落的 `if self.grip is not None` 分支本来就是按"没有抓握时退化成改之前的行为"写的，`self.grip` 现在永远是 `None`，这些分支天然永不进入，没有逐条手动摘除）、`scripts/acp/{replay_episodes,render_replay}.py`（`--grasp` 录制/画图选项）、`scripts/acp/ladder/mount_feasibility.py`（它的 `graspcap` 模式——这是唯一一个真的 `import` 了 `tasks/acp/grasp.py` 的梯子数据流水线脚本；其余用 `hand_grip.py` 给 v8 数据集做 DH116S 握持中心 IK 的 `ladder/*.py` 工具属于数据生成工具，不在"配置和奖励"范围内，没有动）。
- 开关 / 默认：无新开关；上面列的 `ACP_GRASP*` 环境变量全部不再存在（设了也没有代码读它们）。
- 验证：本地沙箱没有 torch / mjlab，`find src -name "*.py" | xargs python3 -m py_compile` 全量通过；全仓库 grep `grasp|GRASP|grip|GRIP|finger|dh116s` 逐条看过剩下的命中，确认都是注释/历史数据集 changelog，或者是已经被 `if self.grip is not None` / `getattr(env, "grasp", None)` 挡住、永远进不去的分支。**没有做真实 import 或训练验证**——下次在服务器上用这个分支之前，先 `python -c "import instinct_mj.tasks"`（或任意一个现有 check 脚本）确认能正常跑起来，有空的话再跑一小段 RP1 Stage 1 训练确认奖励/观测维度对得上。
- 实验效果：待补（还没有用这个分支跑过训练）。

### 2026-12-05

#### 梯子地形目标高度课程：level 0-1 的目标从梯顶降到一个仍需要爬的中间高度（未提交）
- 原因：Stage 3（`Instinct-ACP-Stage3-RP1-v1`）梯子地形的目标一直设在梯顶（level 0 约 2.36 m，`target_pos_w` = 梯顶高度 + `BASE_STAND_HEIGHT`），level 0 成功率约 4 %，`success_ema` 到不了晋级阈值，`level` 永远卡在 0；失败主要是 `base_pos_too_far` 和 `goal_time_out`。把"一次爬到梯顶"拆成几个可达的子目标。
- 改动：
  - `tasks/acp/goal_terrains.py`：新增 `LADDER_PLATFORM_X`（把 `build_ladder` 里原来的魔数 `x_t = 2.0` 换成具名常量，供外面复用，几何不变）；新增 `LADDER_GOAL_MIN_RUNGS = 4`、`LADDER_GOAL_MIN_HEIGHT ≈ 1.11 m`（第 4 根横档再上一个横档间距，和梯顶"再上一个横档间距"的算法一致）；`ladder_subgoal(height_full, frac)`（从 `LADDER_GOAL_MIN_HEIGHT` 到该 tile 梯顶高度的线性插值）、`ladder_x_of_height(height_full, h)`（给定高度在梯子中线上的 x，沿梯子直线反算）。
    - 为什么是 4 根横档而不是用户原话的 1-2 根（约 0.5-1.0 m）：量出来 1-2 根横档的高度只有 0.17-0.41 m，单腿抬一下就能上去（`box_ascent` 已经在练无手支撑踩上 0.70 m 高的箱子），子目标太低的话根本不需要抓栏杆、不是"爬梯子"；4 根横档 ≈ 1.11 m，明显超过单步能上的高度，从第一个子目标起就要用手抓栏杆，和梯顶时的爬法一致。
  - `tasks/acp/mdp/goal.py`：
    - `ladder_goal_enabled()`：读 `ACP_S3_LADDER_GOAL`（默认开；`off`/`0`/`false`/`no` 关闭，回到梯顶目标）。
    - `LADDER_GOAL_EMA_SPAN = 0.5`（和 `GoalTerrainCurriculum` 默认的 `promote_ema` 相同取值，但不读它、各自独立的常量，避免隔空耦合）、`ladder_subgoal_height(height_full, success_ema)`：`frac = clamp(ema / 0.5, 0, 1)`，调 `goal_terrains.ladder_subgoal`。等到该地形的 `success_ema` 爬到 0.5（晋级线）时子目标已经等于梯顶，即"够资格晋级时已经在爬全程"，晋级后 `success_ema` 不会重置，但会按新一级的实际成功率继续更新，如果新一级一开始爬不上，子目标会在几个回合内自动回落（不是晋级即清零的硬重置）。
    - `AcpStage3GoalCommand`：新增 `_ladder_type_idx`（arena 里 "ladder" 的类型下标，没有则 -1）、`_ladder_curriculum_active`（懒加载属性：`"goal_terrain" in env.curriculum_manager.active_terms`，即地形课程是否在跑）、`_ladder_subgoal()`（按 `tile` 的梯顶高度和该 env 的 `success_ema` 算子目标世界坐标，写回梯子中线上的点）。`sample_reset()`：梯子地形、训练中、非 retention 回合时用子目标替换梯顶目标；其余地形、reference env、retention 回合、`ACP_S3_LADDER_GOAL=off`、地形课程不在跑（`eval_goal` / `render_goal` / `check_goal_grasp` / `eval_planner_use` 都会 `cfg.curriculum.pop("goal_terrain", None)`）都不受影响，一律是原来的梯顶目标。
  - `scripts/acp/check_stage3.py`：`check_layout` 对梯子地形改用同一套函数算期望目标（而不是假设目标落在某个箱子表面上，子目标本来就不落在箱子表面）；新增 `check_ladder_goal`：扫 `success_ema` ∈ {0, 0.1, 0.25, 0.5, 0.75, 1.0} 验证子目标高度单调上升、ema=0 时等于 `LADDER_GOAL_MIN_HEIGHT`、低于梯顶，以及（把 `_ladder_curriculum_active_cache` 临时置 False，模拟地形课程不存在）地形课程不在跑时即使 `success_ema=0` 也始终是梯顶目标。
- 开关 / 默认：`ACP_S3_LADDER_GOAL`（布尔，默认开；`off`/`0`/`false`/`no` 关闭）。
- 验证（4090-48-4，新建 worktree `/data/miku/work/InstinctMJ-ladder-goal`，没有改动正在跑的 `InstinctMJ-progress-g1` / `InstinctMJ-progress`）：
  - 本地：`ast.parse` 三个改动文件通过（本地沙箱没有 torch / mjlab，没法在本地跑真实 import）。
  - 服务器 GPU1（`check_stage3.py --num-envs 64 --steps 200`，RP1 Stage 3）：全部项通过（`OK`）。新增的 `== ladder goal-height curriculum ==`：level 0（6 根横档，梯顶 1.584 m）在 ema {0, 0.1, 0.25, 0.5, 0.75, 1.0} 时子目标高度 1.113 / 1.207 / 1.348 / 1.584 / 1.584 / 1.584 m——单调、ema=0 处等于 `LADDER_GOAL_MIN_HEIGHT` 1.113 m、低于梯顶；地形课程不在跑时 ema=0 仍给出梯顶高度。原有的 `check_layout`（spawn/goal 落在地形表面）、env vs 解析式 reward 对拍（`goal_progress` 等相对差 0）、`goal_fall` 对拍、晋级/降级/retention/curriculum-through-reset 等全部照旧通过，说明这一项之外没有破坏既有对拍。
  - 评测隔离的端到端尝试：试过用现有的 `gripsoft_term_v24_s2`（Stage 2）checkpoint 跑 `eval_goal.py --types ladder`，但 Stage 3 runner 要求 checkpoint 来自 `contact_source='planner'` 的 Stage 3 训练，拒绝加载 Stage 2 checkpoint（和这次改动无关的既有限制，此前没有现成的 Stage 3 checkpoint）；没有另外去训一个 Stage 3 checkpoint 来跑这个评测。"eval 仍用梯顶目标"这一点由 `check_stage3.py` 的 `check_ladder_goal`（上面那条单测）证明：直接复现了 `eval_goal.py` 之类脚本弹出地形课程后 `_ladder_curriculum_active` 读到的那个条件，而不是训练一个 checkpoint 再跑一遍评测脚本。
  - 没验证：真正用这个开关训练之后 level 0-1 的成功率是否真的提上去了（下面「训练 / 评测记录」待补）。
- 实验效果：待补（还没有用这个改动开始训练；下面给出下一步训练验证的建议）。


#### goal_progress 改成纯进度差（γ = 1），价值上界按整回合计入（80d124e）
- 原因（progress_v24_s3 两个 run 跑到 it 2210 时看到的，见下面 ef086b1 一节的中途观察）：
  - γ = 0.99 时这一项是 `weight × (0.99 Φ' − Φ)`：原地不动每步扣 30 Φ，离目标越近扣得越多。想象里均值 −16.5（move2goal +31.5、standatgoal +8.4），实际成了"靠近目标的罚项"，不是进度奖励；梯子等级仍是 0。
  - `max_step_reward(goal=True)` 把 3000 整个权重当成每步都能拿到，目标 critic（Vfs）的价值上界从约 123 变成约 6123，等于不截断。
- 改动：
  - `tasks/acp/mdp/goal.py`：`goal_progress` 的 γ 默认 1（`PROGRESS_GAMMA`、`progress_gamma()`），即 `weight × (Φ' − Φ)`：不动为 0，前进时 = `weight × 朝目标的速度 × dt / d_ref`，后退扣回同样多。想象端读同一个参数，不用改。
  - `rl/acp/stage3_mdp.py`：`max_step_reward(goal=True)` 不再包含 `goal_progress`；新增 `goal_progress_bound()` = `weight × dt`（这一项折扣和的上界，对任何 γ ≤ 1 成立，推导在 docstring）。`stage3_runner.py`：`v_max_goal = 每步项上界 / (1 − γ) + goal_progress_bound()`，第一次策略更新时打印两个上界。
  - `ACP_S3_PROGRESS` 现在也接受 `off / false / no`（注释里一直这么写，代码原来只认数字）。
- 开关 / 默认：`ACP_S3_PROGRESS_GAMMA`（默认 1；`0.99` 回到 ef086b1 / 051f469 的形式，必须在 (0, 1]）；`ACP_S3_PROGRESS`（权重，默认 3000，`0 / off` 关闭）。
- 验证（4090-48-4 GPU 4，RP1 Stage 3、v24）：
  - `check_stage3`（64 env × 200 步）全部通过；`goal_progress` env vs 解析式相对差 0；同样的小随机动作下它的 mean|env| 从 7.13（γ 0.99）降到 0.605（γ 1），即原地不再扣分。
  - 12 次迭代的 Stage 3 训练（512 env，从 gripsoft_term Stage 2 m10000 起）打印 `value bounds: Vm 23.0, Vfs 183.0 (goal_progress: episode bound 60.0, gamma 1.0)`（123 + 60）。第一次冒烟打印的是 6183：筛选条件写错，这一项仍从"不在 REF_ONLY_TERMS"那条漏进去，改掉后才是 183。
  - 没验证：`ACP_S3_PROGRESS_GAMMA=0.99` 的整条路径（代码路径和 051f469 相同，只是上界换了）。
- 实验效果：待补（progress_g1_v24_s3 两个 run，见「训练 / 评测记录」）。

#### RP1 模型文件每台机器共享一份，新 worktree 不用再拷（0d78142）
- 原因：`robot_24dof.xml` 和 `meshes/` 不进仓库（rp1_description 没给许可证，仓库又是公开的），以前放在每个 worktree 的 `assets/resources/acp_rp1/` 里，被 git 忽略，所以每建一个 worktree 都要手动拷一遍（12-04 4090-15 的 gripsoft run 就死在缺这个文件上）。直接提交进仓库的方案因为许可证问题没采用。
- 改动：
  - `assets/acp_rp1.py`：模型目录 `ACP_RP1_MODEL_DIR` 按顺序取：环境变量 `ACP_RP1_MODEL_DIR` → worktree 自己的 `resources/acp_rp1/`（里面有 `robot_24dof.xml` 时，即旧布局，已有 worktree 行为不变）→ `~/rp1_resources/acp_rp1/`（每台机器一份）。机器人和 DH116S 手的网格都从这里读；手的 `dh116s_<side>.xml` 仍在仓库里。
  - `fetch_rp1_description` 下载到 `ACP_RP1_MODEL_DIR`；`build_rp1_dh116s` 默认输出到那里，同时刷新仓库里的两个手部文件；`finger_physics_test` 跟着改。`.gitignore` 里旧路径继续忽略。
- 开关 / 默认：无行为开关；`ACP_RP1_MODEL_DIR` 只用来指定别的模型目录。
- 验证：
  - 4090-48-4：没有模型副本的新 worktree（读共享目录）和带副本的旧 worktree 编译出的机器人（nq 31、71 个 geom、29 个网格、39.109 kg）及左右手，几何 / 惯量 / 关节范围 / 网格顶点的摘要完全一致；Track、Stage 3 的 RP1 env cfg 能加载；环境变量覆盖生效。
  - 4090-48-4 GPU 6：没有模型副本的 worktree 上 Stage 3 RP1（v24，512 env，从 gripsoft_term Stage 2 m10000 起）训练 6 次迭代并存盘。
  - 4090-48-1：`build_rp1_dh116s --out-dir <临时目录>` 正常生成，写回仓库的两个手部文件和已提交的逐字节相同。
  - 没跑：`fetch_rp1_description` 的真实下载（下载逻辑没动，只改了目标目录）。
- 实验效果：不改变任何数值（编译出的模型相同）。共享目录目前在 4090-48-1 和 4090-48-4 上建好（64 个文件，67 MB）；其他服务器已有的 worktree 照旧用自己的副本，`fleet/deploy.sh` 部署时会把 `~/rp1_resources` 一起带过去。

#### check_stage3：`track_planned_contact` 的对拍补上冻结落点（对拍脚本的问题，训练不受影响）
- 原因：`051f469` 上 `check_stage3` 只有一项不过：`track_planned_contact` 解析式和 env 相对差 0.25（阈值 0.05）。这个差从 12-02 `ACP_PLANNED_CONTACT=surface` 成为默认形式起就有（下面 953fc25 一节记过"改动前就有"），和 `goal_progress` 无关。
  - env 的 `rewards.track_planned_contact`（surface）：接触中的部位拉向**冻结落点**（最后一次离地时的目标），状态记在 command term 上。
  - 对拍调用的 `reward_mixed(planned=None)` 没有冻结落点，接触中的部位直接不计分，所以两边差出一截。
  - 训练不走这条路径：`runner.sync_env_reward` 丢掉 env 的这一项，用规划器目标和 runner 自己维护的冻结落点（`frz_w` / `frz_m`）重算；想象端用 `planned_targets` 带冻结落点。
- 改动（只改 `scripts/acp/check_stage3.py` 的 `check_rewards`）：surface 形式下，对拍脚本按 env 的规则自己推进冻结落点（`freeze_targets`，新回合清空），用 `planned_contact_reward` 算这一项再和 env 比；不带冻结落点的旧比法保留成一行参考输出，不计入失败。legacy 形式走原来的比法。
- 开关 / 默认：无（跟随 `ACP_PLANNED_CONTACT`，默认 surface）。
- 验证：4090-48-4 GPU 6，RP1 Stage 3、v24、64 env × 200 步（`/data/miku/runs/launch/progress_check_s3d.log`）：
  - `track_planned_contact` 相对差 0.251 → 4.6e-08，`check_stage3` 全部通过（`OK`）；`goal_progress` 相对差 0。
  - 不带冻结落点的参考值这次是 0.171（上一次 0.251，随采样变）。
- 实验效果：不改变训练和评测的任何数值。

#### Stage 3 统一的 3D 势函数奖励 goal_progress（全 goal 地形）（ef086b1、051f469）
- 改动：
  - 新奖励项 `goal_progress`（`tasks/acp/mdp/goal.py`）：potential-based shaping `r = weight × (γ Φ(s') − Φ(s))`，`Φ = clamp(1 − d3 / d_ref, 0, 1)`，`d3` 是骨盆到目标点的 3D 距离，`d_ref` 是 tile 的出生→目标距离（`GoalArenaTables.progress_ref`，按 spawn / goal patch 的加权中心算）。作用于所有 goal 地形，参考 env 上掩码为 0。
  - `move2goal` 的水平项不动，新项叠加；上一状态的势取 goal 命令上存的骨盆位置（回合第一步为 0）。
  - 注册在 `acp_stage3_env_cfg.make_stage3_rewards()`；权重 `ACP_S3_PROGRESS`（默认 3000，`0` 关闭；50 Hz 下一次完整爬升的势总额约 `weight × dt` ≈ 60，约 move2goal 整回合的 12 %）。
  - 想象端同步：`ACPStage3MDP.goal_terms` 用 `progress_prev`（transition 起始骨盆，`_return_goal` 的 `fk_start`）算同一个势函数，`GOAL_TERMS` 和 `max_step_reward(goal=True)` 都包含它；`check_stage3` 的 env vs 想象对比传入 env 记录的上一状态骨盆（`_progress_prev_used`）。
- 原因：S3 goal env 的奖励只有水平速度，梯子（和高台阶）的垂直进度没有任何信号：12-05 的 gripsoft_term v24 S3 里 `terrain_level/ladder` 两路都是 0、eval 梯子全 0 且全是 15 s 超时。统一的 3D 势函数比按梯子特判更符合“到达目标”的语义，potential 形式不奖励上下摩擦。
- 开关 / 默认：`ACP_S3_PROGRESS`（权重，默认 3000；`0` 回到只有 move2goal 的旧行为）；gamma 0.99，参数 env / 想象共享。
- 验证：`py_compile` 6 个文件通过；`check_stage3`（4090-48-4，RP1 Stage 3、v24）里 `goal_progress` 的 env vs 解析式相对差为 0，补上 `track_planned_contact` 的冻结落点后整份检查通过（见上一节）；训练见「训练 / 评测记录」的 progress_v24_s3。
- 实验效果：待补（progress_v24_s3 跑完后补）。训练中途看到的两点（it 2210，见该 run 记录）：
  - ef086b1 注册奖励时用了没导入的 `GOAL_COMMAND`，Stage 3 任务一建 env 就 NameError（`py_compile` 查不出），051f469 改成 `acp_cfg.GOAL_COMMAND`。
  - 这一项在想象里的均值是**负的**（约 −16.5，同时 move2goal +31.5、standatgoal +8.4）：γ = 0.99 的势函数形式里，原地不动每步是 `(γ − 1) × Φ × weight` = −30 Φ，离目标越近扣得越多；它不改变最优策略（回合内求和只剩首尾两项），但量级和 move2goal 同级，不是原来估的 12 %。
  - `max_step_reward(goal=True)` 把 3000 整个权重算进每步上界，目标 critic 的价值上界 `v_max_goal` 从约 123 变成约 6123，等于不再截断（这一项整回合的总额其实不超过 `weight × dt` ≈ 60）。两点在 80d124e 改了（见上一节）。

#### Stage 3 的 `arm_posture` 也豁免"规划器给了手部目标"的手臂（66076e9）
- 改动：
  - `rl/acp/runner.py` 的 `plan_contacts`：把规划器输出里有效的目标掩码（只算本步拿到规划器指令的环境）写到 `env.planner_target_mask`（N, 9），每次做动作前更新，所以它就是这一步开始时策略拿到的规划结果。
  - `tasks/acp/mdp/goal.py` 的 `arm_posture`：一条手臂的"忙"条件从"肘或手**已经在接触**"放宽为"接触**或**规划器给肘或手的目标有效"。没有 `planner_target_mask` 属性时（`check_stage3.py` 的对拍脚本）行为不变。
  - `stage3_mdp.goal_terms` 的说明同步。想象一侧本来就用规划器掩码（`planned_mask`），这次是让真实转移上的环境奖励（`sync_env_reward` 用的就是环境奖励项）与想象一致。
- 原因：Stage 3 的梯子一直是 0。分析发现目标环境里手部只剩惩罚：`track_grasp` 在 Stage 3 权重 0，`grip_effort` −0.5 全环境生效，`arm_posture`（−2.0）又把没有接触的手臂往默认姿势拉，于是策略干脆不伸不抓（`goal_held_frac` 持续下降，`diag_ladder_s3` 一次都没抓住）。规划器给出手部目标时，手臂应该被当作"要用"的手臂。
- 开关 / 默认：没有环境变量，默认即新行为。`ACP_ARM_POSTURE` 仍然控制这一项的权重（0 / off 关掉整项）。
- 验证：`py_compile` 通过；4090-48-1 上从新 commit 建 worktree `/data/miku/work/InstinctMJ-armfree`（起重前把 `assets/resources` 从 gripsoft-term 拷过去，仓库里不带），跑单测 `test_armfree.py`（假环境，覆盖"无掩码 / 左手目标 / 右肘目标 / 左肘接触 / 非目标环境"五种情况，全部通过）；用 v24 数据 + v24 cdist Stage 2 m10000 起 60 次迭代的 Stage 3 冒烟，规划器正常运行、无报错，`arm_posture` 仍是 −2.0。
- 实验效果：待补（需要在 Stage 2 → Stage 3 的训练里重训对比，看梯子和 `goal_held_frac` 有没有起色）。

### 2026-12-04

#### 两个诊断评测脚本：规划器输出干预（`eval_planner_use.py`）、跟踪器接触目标干预（`eval_tracker_targets.py`）
- 改动：
  - `scripts/acp/eval_planner_use.py`：在 `eval_goal` 同一套目标环境上（同一 arena、出生点 / 目标采样、成功判定、同一 torch seed），把策略读到的东西逐项干预后各跑一遍回合队列，看成功率：`none`（规划器的 9 个接触目标全部置零）、`feet_none` / `feet_only` / `arms_none` / `arms_only`（只删足部 / 肘腕 / 保留其中一组）、`shuffle`（用别的环境的规划器指令）、`shift_x` / `shift_xn` / `shift_y` / `shift_yn`（有效足部目标沿骨盆朝向坐标系的 x / y 平移 `--shift`，默认 0.15 m）、`scan_center`（策略的 9×7 高度扫描换成骨盆正下方那一格，规划器仍读真实扫描）、`scan_center+none`（两样都没有）。
  - 同时量**落脚点跟随**：每次落脚（实测接触从"离地 ≥ `--min-air` 步"变成"着地"）记录踝关节水平位置，与 `lag` 步之前**原始**（干预前）规划器给该脚的目标比较，投影到那一步的骨盆朝向坐标系。平移干预的"跟随增益" = (平移后落脚均值 − 基线均值) / 平移量，1 = 脚落在平移后的目标上，0 = 落脚与目标无关。
  - `scripts/acp/eval_tracker_targets.py`：包装 `eval_tracker`，在策略观测归一化器的入口挂一个钩子，对接触目标做 `none`（全置零）或沿 x / y 平移，用于 Stage 1（参考接触目标）和 Stage 2（规划器接触目标）。只影响策略读到的观测，不改环境。
  - 两者都复用环境的 `targets_slice` / 扫描切片和 `AttentionContactPlanner.decode`。
- 原因：同事提出 Stage 3 的策略可能是靠自己的高度扫描 + 目标奖励端到端过地形，规划器只对手部有用；要在我们的设置里验证。
- 开关 / 默认：独立诊断脚本，不进入训练和评测默认流程，无环境变量。
- 验证：4090-48-1 GPU 0 小规模冒烟（3 类地形 × 2 级 × 8 回合 × 4 种干预）跑通；全量结果见「训练 / 评测记录」的 `gpolicy_s23` 一节。`eval_tracker_targets.py` 的平移干预还没跑完（见该节）。
- 实验效果：见「训练 / 评测记录」。

#### RP1 连续握力与握力消耗（2c7dbd3、8d4a2c9）
- 每只手的握紧程度由 `g = sigmoid(a / 0.5)` 给出。弹簧阻尼力先限幅到 250 N，再乘以已挂杆手的 `g`。仿真和想象共用握持强度与锚点的处理，世界模型增加 8 维握持上下文。
- 默认启用。用 `ACP_GRASP_SOFT=0` 恢复离散抓放。默认 `ACP_GRIP_EFFORT=-0.5`，对两手已挂杆的强度平方取均值后加权。平均握力按挂杆手计数，力饱和率按各手的 `g × 250 N` 计算。
- 4090-48-1 上，逐步对照覆盖 64 个环境、300 步，抓放、握持奖励和握力消耗一致。混合 v24 的 Stage 1 在 `ffc9aa9` 上完成 80 轮冒烟，前 20 轮只训练世界模型。统计修正在 CPU 上核对了分母、空样本和消耗梯度。
- 正式训练结果待补。旧硬开关 Stage 1 的 `grasp/close_cmd_frac` 在第 30000 轮为 0.8342（cdist）和 0.9589（nocdist）。

#### Stage 1 终止条件和同事一致；Stage 2 / 3 的摔倒倾斜阈值改成同事的（26ef9ef）
- 改动：
  - RP1 Stage 1（`Instinct-ACP-Track-RP1-v1`）的失败条件换成同事 PartyMimic 的默认（`partymimic/acp/mdp.py` `TermCfg`）：骨盆高度 `|z − z_ref|` > 0.25 m（`base_pos_too_far`）、倾斜 `|R_zz − R_zz_ref|` > 0.8（`base_pg_too_far`）、骨盆水平距离 > 0.5 m（`base_xy_too_far`），每步和同一时刻的参考帧比较（窗口 0）。脚终止 `foot_pos_too_far`、躯干 `contact_violation` 关掉（阈值 `UNREACHABLE`，runner 仍记录），`pelvis_fall` 和片段结束处的两项不注册。入口 `acp_env_cfg.apply_stage1_terminations`。
  - Stage 2 / 3 保持我们的距离检查（`apply_eval_terminations`：任何时刻骨盆水平 / 竖直 > 1.0 m，片段结束时水平 > 0.5 m、竖直 > 0.25 m），摔倒 `pelvis_fall` 的倾斜判据改成同事的 `|R_zz − R_zz_ref|` > 0.8（原来是固定 70° 倾斜、参考更倾斜时放宽 20°）。高度判据（骨盆低于 0.4 m，参考更低时放宽）不变。`FailureSpec.fall_tilt_deg / ref_tilt_margin_deg` 换成 `fall_tilt`，`failure.fall_limits` 只返回高度限。
  - `eval_tracker` 对 Stage 1 任务也套用 Stage 2 / 3 的评测失败集，鲁棒评测的成功判据不随 Stage 1 的训练终止变。
  - 新增仓库根目录 `AGENTS.md`：改代码和调试默认在服务器上，以及上面的终止条件约定。
- 原因：Stage 1 和同事的实验对齐，方便直接比较；摔倒的倾斜判据和同事的阈值写成一样，Stage 2 / 3 的距离检查保留我们的。
- 开关 / 默认：`ACP_STAGE1_TERMS`（默认 1，只在 `ACP_EVAL_TERMS=1` 时生效）；`ACP_STAGE1_TERMS=0` 时 Stage 1 和 Stage 2 / 3 一样用评测失败集；`ACP_EVAL_TERMS=0` 仍是旧的跟踪终止集（含脚 0.5 m 和躯干接触）。Stage 2 配置 `stage1_terms=False`，不读这个变量。摔倒倾斜没有开关（旧的 70° 判据已删）。
- 验证：py_compile 通过；4090-9 CPU 上构造 RP1 Stage 1 / 2 / 3 任务 cfg（ACP_DATASET=v16）：Stage 1 只有 base_pos_too_far 0.25、base_pg_too_far 0.8、base_xy_too_far 0.5（脚终止关），Stage 2 / 3 是评测失败集且 pelvis_fall 的 fall_tilt=0.8；fall_ratio 小张量测试（直立参考：倾斜 70° 不触发、80° 触发；骨盆 0.3 m 触发、参考同样 0.3 m 不触发）；4090-48-1 GPU 2 上 Stage 1（Instinct-ACP-Track-RP1-v1，ladder-only 数据集，512 env）跑 60 次迭代无报错。没跑 Stage 2 / 3 的训练和 eval_tracker（只验证了 cfg 和失败判据）。
- 实验效果：待补（Stage 1 / 2 / 3 用新终止条件训练后补，对照 v24 上用旧终止条件的 run）。
- 注意：新的摔倒倾斜判据对称，和同事一样：机器人比参考更直立、R_zz 差超过 0.8 也算摔倒（例如参考躺平或接近躺平、机器人却直立），这和旧判据不同（旧的只看机器人本身是否倾斜）；参考直立时，机器人倾斜约 80° 以上才触发，比原来的 70° 略松。get_up 类参考片段上的影响要看 Stage 2 / 3 的评测数字。

#### 采样器先验改为按"权重 × 时长"分配；训练集换成 v24（642c666）
- 改动：
  - `ReturnBins` 的片段权重先验从 `base_b = w_c / n_c` 改成 `base_b ∝ w_c`：片段的每个 1 s bin 都拿到片段权重，所以一个片段的先验质量 = 权重 × bin 数（时长），一个来源的占比 = Σ 权重 × 时长。这个先验同时是 explore 那一半和聚焦项的先验。
  - 启动时的 `[bins] clip-weight prior (...)` 一行会写明是哪种先验，并给出各来源的占比。
  - `MOTION_FOLDER` 换成 v24：v23 去掉 climb_yzq 里 php_highclimb（40）、php_lowclimb（40）、climbing_up_down（9）共 89 段，它们的时长占比 6.6 % 全部给梯子。详见 `docs/datasets/training_mix.md` v24。
  - `merge_datasets --exclude`、`split_holdout` 的说明改成按时长先验的含义（代码没改）。
- 原因：v23 的权重按时长占比构建（`build_v23.sh`），采样器却按片段数分配权重。梯子片段平均 21.5 s，实际只拿到 5.5 %（目标 13.5 %）；vault 片段最短，拿到 18.3 %（目标 10 %）。gpolicy 两条 s1 训练里，梯子前 1 万 iter 只占约 3 % 的起点，到 m30000 梯子 0 / 224。用户 12-04 选了改采样器先验，同时删掉两条训练都完全没学会的 PHP high / lowclimb 和 climbing_up_down。
- 开关 / 默认：runner 配置 `return_clip_weights_by_time`，默认 True（新的时长先验）；False 回到旧的按片段先验。只在 `return_clip_weights=True` 时生效（RP1 三个阶段默认开，G1 默认关）。用 `ACP_DATASET=..._v23` 可以回到 v23。
- 验证：py_compile；在 4090-48-1 上用真实片段长度（stub motion buffer，CPU）构造 `ReturnBins`：
  - by_time=False 在 v23 上复现了旧的占比（梯子 5.5、vault 18.3 %）。
  - by_time=True 在 v23 上的占比是梯子 13.5、vault 10.0、梅花桩 12.2 %，和构建目标一致。
  - by_time=True 在 v24 上：梯子 20.2、climb_yzq 5.4 %，其他来源和 v23 相同。
  - 还没在训练里跑过。
- 实验效果：待补（需要用 v24 + 新先验重训 gpolicy s1）。

#### 策略自己控制双手抓 / 放，世界模型和想象里同步（4078904）
- 改动：
  - 新抓握模式 `ACP_GRASP=policy`（`tasks/acp/grasp.py` 的 `PolicyGraspCfg` / `PolicyGrasp`），三个阶段都用。
  - **动作**：多 2 维（`grip`，左手、右手，> 0 表示握），排在 24 个关节后面，共 26 维；这两维不驱动任何关节。
  - **抓放规则**：每个环境步判断一次。指令为"松"就干净松开。指令为"握"且手里没握东西时，抓住离握点最近的一根杆，条件是距离 ≤ r_hand + 6 cm、手速 < 0.5 m/s。可抓的杆是参考片段地形上的任意一根，Stage 3 目标环境里是所在地块上的杆。不看参考标签，也不判断应该抓哪根。弹簧、250 N 力上限、拉开 8 cm 滑脱和滑脱后的冷却时间都和原来的力抓握一样。
  - **观测** `grip_state`（8 维）：每只手是否握住；握点到最近一根杆表面的向量，用估计的骨盆朝向坐标系表示，离杆超过 0.2 m 时为 0。
  - **奖励** `track_grasp`：两只手取平均，每只手"握住与否"和"参考手是否握着杆"一致就得 1 分。权重和 `track_contact_target` 一样（1.5）。Stage 2 随 `1 - eta_rew` 淡出；Stage 3 只算参考环境，权重 0，和其他参考接触项一致。
  - **世界模型和想象**（`rl/acp/grip.py`）：想象里用和仿真完全相同的规则推进抓握状态：世界模型那一步之前判断抓 / 放，结束状态上判断滑脱。世界模型输入多 8 维，是这一步的抓握状态（是否握住，以及骨盆坐标系下的锚点 - 握点），让它学到弹簧拉力的作用。回放缓存里存"这一步用的抓握"（世界模型训练窗口用）和"这一步之前的抓握"（想象起点用）。想象里的 `grip_state` 和 `track_grasp` 用的也是同一套函数。
  - 动作维数变成 24 + 2：观测里的上一步动作、回放缓存、归一化器都跟着变；`mdp.pad` 只映射关节；两维握指令单独加采集噪声（`grip_action_noise` 0.3）。24 维动作的旧 checkpoint 不能加载，会直接报清楚的错误。
  - 顺带修了两个问题：`train_pipeline.sh` 里某个阶段的最新 checkpoint 已经是 `model_N`、但 `.done` 没写出来时（在最后一次存盘后被停或被杀），现在直接标记为完成，不再每次续训 0 步、永远卡在这一阶段；`bar_closest` 去掉了一次主机到显卡的张量拷贝，否则策略更新的 CUDA graph 捕获会报错。
  - 新增检查脚本 `scripts/acp/check_policy_grasp.py`：在同一批真实状态上对比仿真和想象的抓放。
- 原因：原来的力抓握在参考标签说"握"时就把手吸在杆上，策略和世界模型都看不到这个状态（`diag_wm_grasp` 的结论），握不握也不由策略决定。12-03 只练梯子的对比里，ACP 和 PPO 都学成了"挂在梯子上不往上爬"。用户 12-03 要求让策略自己控制抓放，并且在世界模型里学会抓和放。
- 开关 / 默认：RP1 三个阶段默认就是 `ACP_GRASP=policy`；`ACP_GRASP=1` 回到按标签计时的力抓握，`finger`、`0` 和原来一样。`ACP_GRASP_FORCE`、`ACP_GRASP_ENGAGE` 对 `policy` 模式也有效。之后用默认设置启动的三阶段流水线都会是 26 维动作，旧的 24 维 checkpoint 不能接着训。
- 验证：
  - `check_policy_grasp`（4090-48-1，64 个环境 × 300 步）：梯子片段的参考关节目标，握指令取"参考手握杆时握"，再随机翻转 5 %。期间抓上 930 次、松开 836 次。想象算出的抓握在每个手-步上都和仿真一致；锚点误差 0.008 mm；`grip_state` 误差 1e-5；参考标签和 `track_grasp` 完全一致；在结束状态上判断滑脱，与仿真逐子步判断的结果 99.99 % 一致。
  - 配置检查：S1 / S2 / S3 都是 26 维动作，`track_grasp` 权重 1.5 / 1.5 / 0；`ACP_GRASP=1` 下配置和原来完全一样；`ACP_CONTACT_DIST` 开和关两种组合都正常。
  - 冒烟流水线（5090D-3，`exp_v16_ladder_only`，1024 个环境，80 / 40 / 40 次迭代）Stage 1 → 2 → 3 全部跑完。第一次冒烟在策略更新的 CUDA graph 捕获时报错，修了 `bar_closest` 后通过。
  - 按用户要求，这次只验证逻辑正确，不看成功率。
- 实验效果：待补，见「训练 / 评测记录」里的 `rp1_gpolicy_cdist_s1` 和 `rp1_gpolicy_nocdist_s1`。

#### contact_target_dist 改成默认开启，权重限定 ≤ 0（f8a5a25）
- 改动：`ACP_CONTACT_DIST` 不设时**默认开启**，设 `0`/`off`/`false`/`no` 才关掉（原来默认关，设 `1` 才开）。`ACP_CONTACT_DIST_W` 如果是正数
  就直接报错：这一项的值是距离（≥ 0），只能当惩罚用，正权重会变成奖励机器人离目标更远。其他参数不变（-2.0/m，轴权重 1,1,2，截断 0.5 m）。
- 原因：用户 12-04 要求这一项默认开，并确认它是惩罚。
- 开关 / 默认：`ACP_CONTACT_DIST` 默认开；`ACP_CONTACT_DIST=0` 回到旧行为。影响 acp_reconstruct 上之后新起的所有 ACP 训练（所有阶段，
  Stage 2 随 `1 - eta_rew` 衰减）。
- 验证：`py_compile` 通过（本机没有 torch/mjlab）。按用户要求没有跑冒烟测试；这一项本身的计算已经在 4090-48-1 的 cdist 训练里跑了 4 小时以上没有报错，
  这次只改了开关的默认值和权重检查。
- 实验效果：同上面 `contact_target_dist` 一节（model_10000 抬脚 0.294 m 对 0.186 m）。Stage 1 it 30000 只练梯子：success 0.52 对
  0.38（无这一项的 `ladonly_acp`），m24000 时 0.34 对 0.05；摔倒（pelvis_fall）0.18 对 0.10 更多。单 seed，详见「训练 / 评测记录」
  `rp1AcpTrackV1_cdist_cdist`。

#### 把 acp-scan-soft 上剩下的 5 个提交搬到 acp_reconstruct（7153673、b028247、eb73bfa、dac3041、ce4274a）
- 改动：按原顺序 cherry-pick `0415148`、`b26eac9`（eval_tracker 迈步指标，见 12-03 一节）和 `19a462a`、`07fdcd6`、`7578ffa`（MOTION_FOLDER
  v20 → v21 → v22 → v23）。之后 `acp_reconstruct` 包含 `acp-scan-soft` 的全部提交，`src/` 只差 `scripts/acp/ladder/mixamo/README.md`
  （acp_reconstruct 自己改的 FBX 路径）。v21–v23 的内容见 `docs/datasets/training_mix.md`。
- 原因：12-04 起默认分支改成 `acp_reconstruct`，用户要求把 `acp-scan-soft` 上有而这里没有的功能都搬过来。
- 开关 / 默认：迈步指标总是输出（`--step-min-steps 3`）；**默认训练集从 v20 变成 v23**（`ACP_DATASET` 可覆盖）。
- 验证：cherry-pick 无冲突；两个改动的文件 `py_compile` 通过；`git log --cherry-mark` 确认 acp-scan-soft 上没有剩下没搬的提交；
  5090D-4 上 v23 目录存在（1618 个 npz，有 SOURCES.txt / build_v23.sh）。v23 只在 5090D-4，别的机器训练前要拷过去。
- 实验效果：迈步指标已在 `steps_v16_all` 里用过（见「训练 / 评测记录」）。fleet 扫描（12-04 01:03）里没有用 v23 的训练，效果待补。

### 2026-12-03

#### eval_tracker 加迈步指标（0415148、b26eac9，acp-scan-soft）
- 改动：每个片段族多报两个数：机器人脚的落地次数 / 参考的落地次数，和双脚同时着地的步占比（机器人 / 参考）。机器人用实测接触、参考用
  接触标签，两边用同样的去抖（开着连续 `--step-min-steps` 步才算着地，关着同样步数才算离地，默认 3），只数离地 → 着地。JSON 里在
  `families.<族>.stepping` 和 `overall.stepping`。
- 原因：yzq 的 PartyMimic（jobs.txt A.73）发现 Stage 1 在参考指令下不迈步（落地次数只有参考的 0.30–0.60、双脚着地 82–93% 对参考
  52–66%），要在我们的 checkpoint 上量同样的东西。
- 开关 / 默认：没有开关，总是输出；`--step-min-steps 3`。
- 验证 / 结果：第一版不去抖，LAFAN 上落地次数比 1.75（实测接触在支撑期断断续续，被重复计数），b26eac9 加了去抖。去抖后 walk4 一批
  1.36，双脚着地 0.81 对参考 0.83，落地次数比仍偏高，所以落地次数比只看趋势，双脚着地占比更可靠。

#### 新增 contact_target_dist：按轴 L1 距离惩罚（afbfa12 = acp-scan-soft 的 8a7ddfc cherry-pick 到 acp_reconstruct）
- 改动：新 reward 项 `contact_target_dist`（`tasks/acp/mdp/rewards.py` 的 `contact_target_dist` + 公用公式 `contact_target_distance`，
  `rl/acp/mdp.py` 镜像想象端），作用于全部 9 个接触体（不只是手）：`sum_b m_b sum_a w_a min(|e_ba|, clip) / max(1, sum_b m_b)`，
  `e = link 原点 - 参考 link 位置`（当前接触帧，或接触前 `dist_target_approach_s` 内的下一次接触起点；`commands.py`/`motion.py` 新加一张
  独立的目标表 `table_dist_target`，不复用 `track_contact_target` 的 0.25 s 窗口），世界 x/y/z 分别加权（`axis_weights`，误差先按 `clip`
  逐轴截断）。这是一个惩罚（权重给负数），不是 `track_contact_target` 那种 0–1 的 exp 核。按 `track_contact_target` 同样方式在 Stage 2
  的 `(1 - eta_rew)` 衰减里。
- 原因：`track_contact_target` 用 `exp(-e²/0.2²)`、只在接触前 0.25 s 才显示目标：脚离下一根横杆还有 0.4–0.5 m 时拿到的 reward 和梯度几乎
  是 0，没有任何力促使机器人抬脚——这是梯子微调时"脚卡在第二根横档不抬"的一个候选解释。改用 L1 距离（而不是会在远处饱和成 0 梯度的
  exp 核）、把目标窗口放宽到 1 s（覆盖整个摆动相，而不只是落地前最后 0.25 s），这样远离目标时梯度也不会消失。
- 开关 / 默认：`ACP_CONTACT_DIST`（"1"/"on"/"true"/"yes" 开，其余都是关，默认关）。开启时 `ACP_CONTACT_DIST_W`（默认 -2.0，每米）、
  `ACP_CONTACT_DIST_AXES`（x,y,z 权重，默认 `1,1,2`，z 权重更高）、`ACP_CONTACT_DIST_CLIP`（每轴误差截断，默认 0.5 m）。关闭时这一项根本
  不注册进 reward 字典（和 `track_planned_contact` 在 Stage 1 权重给 0 但仍注册的做法不同）。
- 验证：本机 `python -m py_compile` 5 个文件通过（本机没装 torch/mjlab，不能 import）。服务器上：4090-9 `smoke_cdist` 冒烟跑通
  （`SMOKE_OK`）；4090-48-1 GPU7 的 `rp1AcpTrackV1_cdist_cdist`（同一份改动，服务器 worktree 上的提交是 4429f9f）从 12-03 20:53 起连续训练，
  12-04 01:03 到 it 22540 没有报错，说明这一项在训练里能正常算。
- 实验效果（初步，详见「训练 / 评测记录」的 `rp1AcpTrackV1_cdist_cdist`）：model_10000 对比 `ladonly_acp`（无这一项），3 条梯子片段 × 3 次，
  两脚平均最大抬脚高度 0.294 m 对 0.186 m，"几乎不抬脚"的次数 0/18 对 5/18，lean30 上 3 次都撑到 608–610 步（对照 80–567 步）。
  方向和设计一致，但样本小、checkpoint 只到 1/3；爬梯成功率的最终结果待补。

#### 项目目录整理（782142a，以及它之后的目录整理提交）
- 改动：`datasets/` 和 `logs/` 都不进 git；`datasets/` 只放从服务器拷下来的数据集预览视频，按 `datasets/<场景>/<版本>/` 存放；`logs/` 放 checkpoint、tensorboard 和训练/评测的渲染视频（`logs/eval/<run>_<checkpoint>/`）。本地原来的 `videos/` 拆到这两处后删掉。仓库里的 Mixamo 梯子 FBX（`ladder_dataset/`，333228a 加入）取消跟踪，原文件放到 `4090-9:/data/miku/datasets/raw/mixamo_ladder_fbx_20261130/`（sha256 已核对）；`.gitignore` 加了 `*.fbx / *.bvh / *.c3d / *.tar.zst`。新增本文档、`docs/datasets/` 数据集归档和 `CLAUDE.md`。
- 原因：数据集只放在云端存储，不进代码仓库；改动、实验、数据版本都要有地方查。
- 开关 / 默认：无，不改代码。`scripts/acp/ladder/mixamo/README.md` 里的 FBX 路径改成了云端路径。
- 验证：`git check-ignore` 确认 `datasets/`、`logs/` 被忽略；FBX 的 4 个 sha256 两边一致。

#### 训练集 v20：加入 yzq 的 climb 和 vault（901bdf9、1dce43f）
- 改动：`MOTION_FOLDER` 改为 `..._amassstairs_v20` = v19 + `climb_yzq_v1`（174 段：or_climb、PHP 双手撑上 0.6–0.76 m 箱子、PARC 箱子等）+ `vault_yzq_stk4_v1`（40 段）。两者各占 10.6% 采样，v19 的片段、权重、剔除项和留出 take 都不变，共 850 段。`partymimic_to_acp --terrain-json` 直接读 PartyMimic 的 terrain.json，非轴对齐的箱子带四元数保留（以前会让整段失败）。
- 原因：训练集里缺"双手撑上箱子"和更多撑越动作；yzq 的库里有现成的 RP1 版本。
- 开关 / 默认：默认用 v20；已在跑的 run 用自己的 `ACP_DATASET`，不受影响。
- 验证：转换脚本的箱子高度检查和 check_tile_fit 通过。数据集只在 5090D-4，还没定稿。

#### Stage 3 空闲手臂姿态项 arm_posture（6c9374f）
- 改动：Stage 3 的 goal env 加一项惩罚：没在用的手臂（肘和手没接触、也没有 planner 目标）偏离默认姿态的关节角平方和，权重 -2.0。env 和想象里同一个公式，日志 `goal/arm_posture`。
- 原因：v16_unify Stage 3 的策略走路时两臂一直向后伸直，没有任何项约束手臂姿态。
- 开关 / 默认：默认开；`ACP_ARM_POSTURE=<权重>` 改权重，`0/off` 关闭。只作用于 goal env。
- 验证：还没有用它训练过。

#### move2goal 改成速度线性奖励（953fc25）
- 改动：Stage 3 的 move2goal 原来是 1[朝目标速度 > 0.1 m/s]（想象里是 sigmoid），改成 `clip(v_toward / min(1.0, v_max), 0, 1)`：楼梯上 0.8 m/s 拿满分，其他 1.0 m/s；超过 v_max 不给分的规则不变。env 项和 `ACPStage3MDP.goal_terms` 同一个公式。
- 原因：旧的门控只要超过 0.1 m/s 就满分，正则项和 slippage 把策略推向最小的步子——v16 Stage 3 在平地上小碎步、楼梯 15 s 超时（约 0.5 m/s）。
- 开关 / 默认：没有开关（用户要求）。之后的 Stage 3 和之前比较 move2goal 数值时注意平均值会变小。
- 验证：check_stage3 的公式检查、env 与解析式对照通过（track_planned_contact 那一项对不上是改动前就有的问题）。

#### 训练集 v19：加入整条的撑越动作（0ca91b0）
- 改动：`MOTION_FOLDER` → `..._amassstairs_v19` = v18 + `vault_yzq_full_v1`（41 段，yzq 的 PKO002/003/014 RP1 重定向，箱高 0.49/0.64/0.77 m，整条不切段，箱子按高度场拟合）。和 parkour_v3 同样的总权重（13.4%），共 636 段。
- 原因：yzq 库里切好的片段几乎都把过箱那几帧切掉了（108 段里只有 7 段真的过箱），整条版才有完整的撑越。
- 开关 / 默认：默认用 v19（已被 v20 取代）。
- 验证：穿模和速度尖峰没有修，属于已知问题。

#### render_goal.py：Stage 3 各地形各等级的视频（bb773b8、4c8dda6）
- 改动：用 eval_goal 的环境（只有 goal env、固定地形格、无课程），指定（地形类型, 等级）每格跑一个回合，EGL 离屏渲染：侧视跟随骨盆，画目标球和到达圈，文字框显示类型/等级/时间/距离，结尾显示结果和触发的终止项。4c8dda6 修了结束的 env 没有 reset 的问题（auto_reset 关着）。
- 原因：eval_goal 只给成功率，看不到每种地形在哪一级、怎么失败。
- 验证：v16_unify Stage 3 m10000 渲染了 16 类 × L0/5/9 共 48 段（本地 `logs/eval/v16unify_s3_m10000/goal_grid/`）。

#### PPO 基线任务和 subset_dataset（de12c09）
- 改动：新任务 `Instinct-ACP-Track-RP1-PPO-v1`：同一个 RP1 跟踪环境，用 instinct_rl OnPolicyRunner + BeyondMimic 的 PPO 参数；env 奖励就是 ACP 想象里的奖励项，两者优化同一个目标；起点在片段上均匀采样。`eval_tracker` / `replay_episodes` 加 `--ppo-task`。`subset_dataset.py` 按正则抽出片段和它们的地形（软链接），例如 v16 的 28 段梯子 → `exp_v16_ladder_only`。
- 原因：梯子上 ACP 一直 0% 成功，要区分是"世界模型/想象学不会"还是"这个任务本身难"，用无模型的 PPO 做对照。
- 验证：5090D-3 冒烟测试通过；对比实验见训练记录 `ladonly_acp / ladonly_ppo`。

#### 训练集 v18：梅花桩改成浅坑（82988b3、efd9202）
- 改动：`stepstones_shallow_pit` 把梅花桩坑底从平台下 1.5 m 抬到 0.15 m，平台和石头的平面范围、顶面不变，用 mj_geomDistance 检查参考动作不碰新坑底（离坑底 ≥ 0.134 m）。得到 `stepstones_v13`，`MOTION_FOLDER` → `..._amassstairs_v18` = v16 只换梅花桩。Stage 3 程序生成的梅花桩地形仍是 1.5 m 坑。
- 原因：梅花桩是训练中成功率最低的一类（v14 Stage 1 末尾约 29% 不失败，失败里 67% 是掉坑的 pelvis_fall），用户要求训练数据改成浅坑。
- 验证：参考动作对新地形的检查通过；stepstones_v13 没写 README、没渲染，未定稿。详见 `docs/datasets/stepstones.md`。

#### stepstones_foreaft：石头前后加长（907eac2，已否决）
- 改动：把石头沿前进方向加长到每次落脚前后各留 15 cm，同一列的石头保持间距。
- 结果：用户否决，候选数据已删除，没有进任何训练集。原因：EKUT 很多石头排成一行、相距约一步，两边各留 15 cm 放不下，19–38% 的落脚达不到。不要再做这一版。

#### 梯子抓握默认改为"抓最近的杆"（4cfa351）
- 改动：外力抓握的 `bar_select` 默认从 "label" 改为 "near"：参考手标签只决定"什么时候可以抓"，抓哪根杆由机器人抓握点最近的杆决定；标签关闭或换杆时松手（0b08a93）。Stage 3 goal env 不变（本来就抓所在地形格最近的杆）。
- 原因：ladfix 对比实验（v16 m22000 续训到 32000、梯子占 60%）：near 的 climb ratio 0.17 vs label 0.09，从梯子中段滑落 0.12 vs 0.32 m，双手同时抓住 0.3 vs 0.1。
- 开关 / 默认：默认 near；`ACP_GRASP_BAR=label` 恢复旧行为。固定在旧提交的 run 仍是 label。

#### 诊断开关 ACP_NO_LEG_RUNG（348d9b5）
- 改动：横杆（半径 ≤ 4 cm 的圆柱/胶囊）设 contype 4 / conaffinity 0，RP1 除大腿/小腿（hip_yaw、knee）外的碰撞体 conaffinity 1|4：横杆穿过大腿小腿，但仍和脚、手、手臂、躯干碰撞。
- 原因：参考动作里膝盖离中间横杆只有 1–3 cm，怀疑策略卡在"一步跨两根横档"是因为膝盖顶杆。
- 开关 / 默认：默认关，`ACP_NO_LEG_RUNG=1` 开，仅用于诊断。
- 验证 / 结果：CPU 检查通过（横杆穿过小腿无接触、在脚下有接触）。实验 `ladfix_nlr`：climb 0.07 vs 对照 0.12，**膝盖碰杆不是瓶颈**。

#### 外力抓握 near 模式和实验开关（099b36c 12-03 00:00、0b08a93 02:19）
- 改动：`GraspCfg.bar_select`（`ACP_GRASP_BAR=label|near`）、`ACP_GRASP_FORCE`（单手上限，默认 250 N）、`ACP_GRASP_ENGAGE`（吸附距离，默认 6 cm）。0b08a93：near 模式下参考标签换杆就松手，且在标签下次变化前不能再抓刚松开的杆。
- 原因：label 模式只能抓参考标签指的那根杆、且要在 6 cm 内；机器人在梯子上落后参考 10–20 cm，几乎抓不住（双手同时抓 ≈ 0%）。099b36c 的 near 原来"抓住后保持到标签关闭"，而参考标签换杆时通常没有松手帧，m27000 回放里双手锁死在低横杆 2.5 s 以上，所以有了 0b08a93。
- 开关 / 默认：当时默认仍是 label，12-03 由 4cfa351 改成 near。
- 验证：同一个 m27000 策略换上 0b08a93，骨盆最高 +0.21 m（原 +0.08），脚抬 0.36 m（原 0.29）。

### 2026-12-02

#### replay_episodes --ref-pd（8975321）
- 改动：不用策略，每步把 PD 目标设成参考关节角（无前馈、根不驱动），带任务的抓握，用来测片段在仿真里能不能走通。
- 原因：想独立于策略判断 RP1 梯子片段是否可爬。
- 结果：平地片段也 1.1 s 就倒，**这个测试分辨不了可行性**，不要再用它下结论。可行性改用 `ladder/mount_feasibility.py`（逆动力学）。

#### diag_wm_grasp：按抓握状态拆世界模型误差（ab9a2d4）
- 改动：加载 checkpoint，用当前策略采真实转移，记录每步的抓握状态/力/杆，再按 wm_update 的方式滚世界模型，按窗口类别（梯子上挂住/能抓没挂/抓放切换/其他来源）输出误差；岭回归探针算"抓握力能解释多少单步残差"。
- 原因：代码审查发现抓握开关/锚点不在世界模型输入和策略观测里，怀疑这是梯子上世界模型误差大的原因。
- 结果：v15 m9721 上梯子窗口误差是非梯子的 5–7 倍，但抓握力只解释约 1.5% 的残差，**不是主因**；误差大头在根姿态、关节位置和腿部速度。

#### 统一失败判定 failure.py（6130c3d）
- 改动：失败判定原来写了三遍（env 终止项、想象里的硬/软终止、eval_tracker 自己的 --xy-max/--z-tol），现在都从 `tasks/acp/mdp/failure.py` 来：每一项是"误差/阈值"，比值 > 1 即失败。eval_tracker 在两种模式下都用同一套失败项，robust 的 success = 片段播完且没有触发失败；去掉 `--xy-max`、`--z-tol`、`success_z`。
- 原因：三处口径不一致（例如 eval_tracker 的 success_z 用 0.25 m，训练用 0.5 m），训练统计和评测结果对不上。
- 开关 / 默认：无新开关，阈值仍由 `ACP_EVAL_TERMS` / `ACP_EVAL_Z` 决定。**6130c3d 之后的 eval_tracker 结果不能直接和之前的比。**
- 验证：CPU 上 20000 个随机状态，每一项触发情况和以前完全一致，想象里的最大比值误差 < 7e-7。

#### 训练集 v16：stairs_v1 权重减半（63957be）
- 改动：`MOTION_FOLDER` → `..._amassstairs_v16`：和 v15 完全相同的片段和地形，只把 stairs_v1 每段权重 1.762 → 0.881（占比 4.5% → 2.3%）。
- 原因：stairs_v1（BONES-SEED 规则楼梯）踏面 17.4/18.8 cm，比 RP1 脚底 23 cm 短：参考里脚底在台阶上的比例中位只有 72%，上楼脚跟悬空、下楼脚尖悬空。用户决定不改地形，只降权重。
- 验证：数据集在 5090D-4，已打包 .tar.zst。

#### stepstones_rect：每块石头变成一个矩形（c047072）
- 改动：由几块相接的盒子拼成的石头（L 形、T 形、台阶形）换成踩踏面高度上的外接矩形，再放大到 1.2 倍面积，石头间距至少 0.20 m。`stepstones_v10` → `stepstones_v11`（37 段，8 块石头被合并）。
- 原因：拼接石头的缝和窄条会让脚踩空。

#### 高度终止（e6c0d1a、41d4d57、1e21479）
- 改动：e6c0d1a 让 eval_tracker 报告片段结束时的骨盆高度误差、爬升比例（climb ratio）和 success_z。41d4d57：`ACP_EVAL_TERMS` 下 `base_pos_too_far` 只看高度、阈值 1.0 m，新增 `clip_end_z_far`（片段播完时骨盆高度差 ≥ 0.5 m 算失败）；三个阶段、想象的硬/软终止、reset bins 的失败标记都跟着改。1e21479 把 `clip_end_z_far` 改成 0.25 m。
- 原因：原来的评测终止只看水平误差，机器人停在梯子/楼梯/箱子底下也能"成功"：v14 训练统计里梯子 45% 不失败，评测爬梯 0%；Stage 1 m30000 所有上行片段 0/32。0.5 m 仍不够：box50 上箱参考骨盆只升 0.33–0.47 m、AMASS 上楼 0.55 m，所以改到 0.25 m；平地类片段从任何起点出发的剩余高度变化都不在 0.25–0.35 m，不会误判。
- 开关 / 默认：默认开；`ACP_EVAL_Z=0` 恢复只看水平。
- 验证：4090-9 冒烟测试 smoke_zterm*/smoke_zend03 通过。

#### Stage 1 / Stage 2 回合上限 26 s（1cc2c2d、e1fcbef）
- 改动：RP1 Stage 2 回合上限 20 → 26 s，Stage 1 10 → 26 s；planner 记录长度跟着上限走。
- 原因：Stage 2 的 planner hindsight 标签只来自"从片段前 10% 开始、走到 90%"的回合；v14 有 25 段梯子长于 20 s（最长 24.5 s），20 s 上限下梯子几乎没有 planner 标签。Stage 1 的 10 s 也从来不能连续跟踪超过 10 s。

#### Stage 3 地形调整：梯子范围、去掉 getup、梯子每级只差横档数（1851809、affd3ae、dc96482）
- 改动：1851809 把 Stage 3 梯子的平台高度、角度、横档间距调到 ladder_v5 参考数据的范围。affd3ae 训练场地去掉 getup 地形（16 类）。dc96482 每一级都是同一架梯子（65°、横档距 0.26 m、最低横档 0.17 m、扶手高出平台 1.0 m），第 l 级有 6 + l 根横档，平台 1.58 m（L0）到 3.70 m（L9）。
- 原因：原来的 Stage 3 梯子和参考数据不重叠；v9 以后的训练数据里已经没有起身动作；用户决定梯子难度只体现在"爬得更多、更高"，而不是换一架梯子或更难的登顶。
- 验证：check_goal_terrains 通过。dc96482 让 vault 地形格的随机抽样也变了。

#### 训练集 v15：去掉 5 段跪地/深蹲 LAFAN（bf6009e）
- 改动：`MOTION_FOLDER` → `..._amassstairs_v15` = v14 去掉 lafan_walk2_subject3_seg14/15、walk3_subject3_seg15/16/17，LAFAN 总占比仍 22.7%，共 595 段。
- 原因：参考穿模视频显示这 5 段膝盖/小腿在 66–100% 的帧里陷进地面 5–13 cm（用户 12-02 决定剔除）。

#### 用户要求的改动默认开启；三阶段失败口径统一；Stage 3 冻结目标修复（d377327、1ec18ae）
- 改动：d377327：`ACP_EVAL_TERMS`、`ACP_CONTACT_TARGET=surface`、`ACP_PLANNED_CONTACT=surface` 都改为默认开。1ec18ae：`ACP_EVAL_TERMS` 作用到 Stage 1/2/3（Stage 3 只作用于参考 env）；修复 `ACP_PLANNED_CONTACT=surface` 的冻结落点在 Stage 3 从不推进（只在 sync_env_reward 里推进，Stage 3 不调用），改成在 collect 里每步推进。
- 原因：用户要求自己提出的改动不设环境变量就生效；Stage 3 的冻结目标全空是 bug。
- 开关 / 默认：评测或续训 d377327 之前的 run 要显式设 `ACP_EVAL_TERMS=0 ACP_CONTACT_TARGET=link ACP_PLANNED_CONTACT=legacy`。
- 验证：修复后，起点就在接触中的脚有 77–95% 带冻结目标。

#### 梯子数据 v10 定稿，训练集 v14；Stage 3 梯子同步（5428d1f、9826c20、34e30ae、0bf7a10）
- 改动：5428d1f（v10）用 `top_stair.py` 像上楼梯一样合成"从梯子跨上平台"，替代倒放下梯动作；9826c20 定稿 lean20/25/30/25_s08 四组（`rp1_ladder_stair_*`，训练形式 `acp_motions_rp1_ladder_v5`，28 段，去掉 35°/40° 组），README 和 .tar.zst 放在 5090D-4 和 NAS；34e30ae `MOTION_FOLDER` → `..._amassstairs_v14`（ladder_v2 换成 ladder_v5，梯子仍占 15.2%，600 段）。0bf7a10：Stage 3 梯子按 v10 数据的样子造（扶手高出平台 1 m、平台顶替一根横档），抓握吸附距离 4 → 6 cm，RP1 默认 `ACP_GRASP=1`。
- 原因：v9 的登顶是把下梯动作倒放再刚性转正，骨盆被拖 27–61 cm、躯干弯 63–76°、平台上转身约 155°；v10 登顶的转身降到 ≤ 17°、关节速度 p95 降到 100–124°/s。4 cm 吸附距离下 10–40% 的参考握杆永远吸不上。
- 验证：fix_start_glitch 0 失败，check_tile_fit 通过；check_goal_grasp 全部 PASS。

#### 梯子 v9 和 BONES-SEED 梯子（cdf7b48、5689caa、9bcf747）
- 改动：v9 用 `mount_stair.py` 合成"站定 → 双手抓杆 → 像上台阶一样踩上第一根横档"的上梯动作，平台离梯子更近；5689caa 让它在各个倾角都能成功（49 段里 42 段达标、5 段剔除）。9bcf747：50 段 BONES-SEED 梯子动作用 hhtools 重定向到 RP1，梯子按手脚接触拟合，不做 IK 修复。
- 原因：v7 的参考人不停步直接冲向梯子，领先脚以约 1 m/s 跨 0.6 m 踩上第一根横档，机器人很难跟。

#### yzq RP1 parkour 库转 ACP（d5b5f5f 12-01 23:30、e32fef8）
- 改动：`parkour_lib_to_pm` 把 yzq 的 PartyMimic RP1 parkour 片段（120 Hz、terrain.json 箱子）转成 50 Hz、沿 +x 前进的片段供 `partymimic_to_acp` 使用；`--fit-boxes` 改读整条未切的重定向输出，按高度场每块平顶区域拟合一个箱子。
- 原因：切好的片段把过箱的帧几乎全部切掉了。产物见 `docs/datasets/vault.md`。

### 2026-12-01

#### Stage 3 目标朝向 = 前进方向 ±0.5 rad（67beaf0）
- 改动：`GoalTile.heading_any` 默认 False，所有地形（平台、四种楼梯、箱子、getup 等）的目标朝向都在前进方向 ±0.5 rad 内采样，不再在 ±π 内均匀采样。
- 原因：均匀朝向时策略提前转到目标朝向，然后倒着、侧着走到目标（move2goal 只看朝目标的速度，不管身体朝向）。

#### Stage 3 goal env 在梯子上可以腕部吸附（29aa975）
- 改动：梯子地形格（`GraspCfg.goal_bar_types`，默认 ("ladder",)）上，goal env 的每只手都可以吸附到离抓握点最近的横杆/扶手，吸附/保持/滑脱规则和参考 env 相同；抓住后只会因滑脱松手。新日志 `grasp/goal_held_frac` 等。
- 原因：抓握的资格来自参考手标签，goal env 没有参考，所以 Stage 3 到达目标的 env 原来在梯子上根本抓不了杆。
- 验证：check_goal_grasp 全部 PASS。

#### track_planned_contact 的 surface 形式（4a3aad7）
- 改动：Stage 2/3：没接触的部位拉向 planner 给的下一次接触点，接触中的部位拉向"冻结的落点"（离地前最后一次的目标），每个部位单独一个核，误差算到连杆碰撞体表面，σ 0.2 m。
- 原因：原论文的项（连杆原点到地形点、一个核、σ 1 m）在 Stage 3 全程约 0.95，几乎没有梯度，却是 goal env 唯一的落脚信号；不冻结直接收紧 σ 会把支撑脚、握杆的手提前拉走（照参考做只有 0.37 分）。
- 开关 / 默认：`ACP_PLANNED_CONTACT=surface`（12-02 起默认），`legacy` 为原论文。`ACP_PLANNED_CONTACT_SIGMA` 改 σ。
- 验证：参考回放 legacy 均值 0.861、无冻结 surface 0.547、冻结 surface 0.843。设计文档 `scripts/acp/ladder/PLANNED_CONTACT_SURFACE.md`。

#### planner 预测接触点可视化（5c1704d、0e837ed）
- 改动：play/eval 视频里在 planner 预测的每个接触点（occupancy > 0.5）画红球。
- 开关 / 默认：play/eval 默认开，`ACP_SHOW_PLANNER_TARGETS=0` 关；训练不受影响。

#### Stage 3 已学地形回放（6fee87f）
- 改动：每次 reset，至少升过一级的 goal env 以 20% 概率在本类型已学会的低等级（[0, 最高等级-1] 均匀）跑一个回合，这个回合不更新课程。
- 原因：课程升级后旧等级会遗忘。
- 开关 / 默认：默认 0.2，`ACP_S3_RETENTION=<概率>`，`0/off` 关闭。eval_goal 不受影响。
- 验证：check_stage3 通过；rp1_ctt_surface_v11_s1 Stage 3 续训 200 次迭代（存档+读档）正常。

#### 训练集 v13：梅花桩改成坑上的石柱并放大（f161dbc 11-30、2d71615、1659ab8、0ccf3b0、54b666e）
- 改动：`stepstones_pit` 把石头之间的地面挖成 1.5 m 深坑（起点/终点平台保留）；`stepstones_grow` 把每块石头放大到至少两只 RP1 脚的面积，石头间距至少 0.20 m。`MOTION_FOLDER` → `..._amassstairs_v13`（梅花桩 stepstones_v10，其余同 v11，615 段）。
- 原因：原地形是在地面上放 5–12 cm 的石头，策略踩地面绕过石头也不会触发终止，算成功；AMASS 原始石头（中位 0.20 × 0.08 m）比 RP1 一只脚（0.23 × 0.08 m）还小。
- 事故：0ccf3b0 在一个过期 worktree 里提交，意外撤销了 5c1704d、d129f51、d929c14、32d007f 的改动，54b666e 恢复了它们，只保留 MOTION_FOLDER 的改动。教训见记忆"服务器上的过期副本"。

#### ACP_FALL_ONLY → ACP_EVAL_TERMS（1bdb12e、d929c14）
- 改动：1bdb12e 加了"只有摔倒才结束"的 Stage 1（`pelvis_fall`：骨盆低于 0.4 m 或倾斜 > 70°，参考本身很低/很斜时跟随参考）。d929c14 改成 `ACP_EVAL_TERMS=1`：Stage 1 的失败就是 eval_tracker robust 的失败——摔倒、骨盆水平误差 > 1.0 m、片段播完时离终点 ≥ 0.5 m（新增 `clip_end_xy_far`）；其他跟踪终止关闭。想象和 reset bins 同口径。
- 原因：contact-target 实验的回放显示只判摔倒时 parkour、平衡木能走完的更多；训练和评测应当用同一个失败标准。
- 开关 / 默认：当时默认关，12-02 由 d377327 改为默认开。

#### Stage 3 goal env 不再因 contact_violation / illegal_reset_contact 结束（9836834）
- 改动：这两个终止项只作用于参考 env；goal env 只因 goal_time_out / goal_fall 结束。
- 原因：getup 地形让 goal env 躺在地上开始，illegal_reset_contact 立刻结束回合；contact_violation 拿 goal env 用不到的参考片段比较，也会误判失败。getup 课程因此永远升不了级，而且想象里没有这两项。

#### planner 记录覆盖最长的成功回合（b1b0083）
- 改动：planner 的 EpisodeRecorder 原来只记前 500 步（10 s），而 Stage 2 回合上限已是 20 s；现在默认记 min(回合上限, 最长片段+1) 步（受 `planner_record_budget_gb` 6 GiB 限制），被截断的回合丢掉无法标注的尾部。
- 原因：16 s 的片段跟完也只有前 10 s 被标注，截断处之前的步还被错标成"前方无接触"。

#### Stage 3 梯子平台加高（d129f51）
- 改动：Stage 3 梯子平台高度 0.70–1.50 m → 1.20–2.00 m。
- 原因：0.70 m 和最高的 box_ascent 一样高，contact-target 的策略像爬箱子一样用手撑上去，根本不用横档，课程一直停在 0 级。（后来被 1851809、dc96482 进一步修改。）

#### Mixamo 梯子 _fix 集转 ACP（32d007f）
- 改动：`mixamo_ladder_raw_to_acp.py`：14 段 Mixamo 梯子修复集（28 自由度机器人空间 npz + terrain.json）转成 ACP 数据集 `acp_motions_rp1_ladder_v3`，梯子扶手是真的倾斜的，地形保留完整四元数。
- 验证：支撑脚间隙在 1 cm 以内、无穿模。

#### track_contact_target（bea947e、575cc38）
- 改动：所有任务新增一项"把每个接触部位拉向参考里该连杆的位置"（Stage 1 满权重，Stage 2 随 1-eta_rew 减弱，Stage 3 关闭），σ 0.2 m，权重 1.5。575cc38 加三种目标：link（参考连杆位置）、point（标注的地形接触点 vs 连杆原点）、surface（接触点到连杆碰撞体表面的距离）。
- 原因：手的接触学不会（梯子），原来只有 track_contact_label，漏接触不扣分。
- 开关 / 默认：`ACP_CONTACT_TARGET=link|point|surface`，12-02 起默认 surface。
- 验证：env 与想象目标一致、奖励差 ≤ 2e-5；参考状态下接触误差 link 0、point 6–16 cm、surface 0–1 cm。三种形式的消融见训练记录 `rp1_ctt_*`。

#### 训练集 v11：梅花桩用原始重定向，只修跳帧（0c71751、01b9f9e、ea34211）
- 改动：`repair_glitch_frames --no-ik` 只做速度尖峰插值和边缘裁剪，不做 IK；`stepstones_raw_to_acp.py` 把原始 hhtools 重定向转成 ACP（不重拟合地形）。`MOTION_FOLDER` → `..._amassstairs_v11`（梅花桩换成 stepstones_v7，37 段，615 段总计）。
- 原因：IK 修复改变了参考动作本身的关节角，用户决定保留原始重定向。

#### 训练集 v10：真实平衡木动捕（4d832dc、bfdf398、888a6c4、7ecc1ea、b82e33b）
- 改动：`beam_mocap.py` 把 KIT balance_on_beam / go_over_beam 真实梁上动捕的 hhtools 重定向转成 RP1 平衡木数据（梁按 RP1 落脚点重建、两侧是坑）；0.25 m 宽的 41 段进训练（beam_mocap_v1），其余 53 段需要更宽的梁，保留为 beam_mocap_wide_v1。`MOTION_FOLDER` → `..._amassstairs_v10` = v8，LAFAN 只留 walk1–4，beam_v3 换成 beam_mocap_v1，各来源占比同 v8。12-01 定稿。
- 原因：之前的平衡木是把平地直行强行收窄到 0.10 m 梁上，动作不真实。

#### 文档：手接触为什么学不会、高度扫描能否看到横杆（e38f7da、3443ad9）
- 内容：分析 v8_grasp_s1 m25000 上手接触奖励在想象里的梯度和脚的差别；实测 17×11 高度扫描在 92% 的握杆帧至少有一根射线打到被握的横杆（9×7 策略扫描 39%），"0.1 m 网格看不到细杆"的猜测基本不成立。

#### 梯子 mount_synth 小修（944520e、b8a7524）
- 改动：合成上梯时把站立点从梯子往后推，让第一步像上台阶而不是小跳；render_compare `--no-overlay` 不画遮挡脚的文字框。

### 2026-11-30

#### 按终止项记录回合结束原因（d940510）
- 改动：日志加 `sim/term/<终止项>` 和 `sim/term/<终止项>/<片段类别>`。
- 原因：只有"失败比例"看不出梯子、LAFAN 是被哪一项终止的。

#### widen_beam（7d3b52d）
- 改动：把平衡木片段的梁宽统一设成 `--width`，beam_v3 → beam_v4（0.24 m，约 3 只脚宽）。

#### 手指抓握的几个崩溃修复（625dea7、a95ff31、fd8d135）
- 改动：apply_finger_grasp 可重复调用（手传感器被加两次导致建场景失败）；finger_ids 用 tensor（形状不匹配崩溃）；class_to_dict 支持 functools.partial（配置导出崩溃）。
- 原因：`rp1_acp_v8_grasp_s1`（ACP_GRASP=finger）启动时依次碰到这三个崩溃。

#### 训练集 v8 定稿（0a6d1b9）
- 改动：`MOTION_FOLDER` → `..._amassstairs_v8` = v4 + 各来源的开头跳帧和速度尖峰修复（stepstones v4、parkour v3、box50 v2、beam v3、amass_stairs v3；ladder_v2 不变），LAFAN 去掉 dance/fight/fightAndSports/obstacles（887 → 526 段，总权重不变）。
- 原因：回放发现重定向跳帧会在 reset 时把机器人踢飞；LAFAN 的这几类动作不需要，obstacles 的障碍物也没有还原（用户 11-30 决定）。用户审阅后定稿。

#### foot_pos_too_far 改到骨盆 yaw 系（a57603f）
- 改动：RP1 Stage 1/2/3 的 `feet_far_from_ref` 用 frame="pelvis"：每只脚相对自己骨盆、在骨盆 yaw 系里比较，阈值仍 0.5 m；想象同口径。G1 不变。
- 原因：世界系下骨盆滞后 0.1–0.3 s 加航向漂移（约占误差 54%）让大部分 LAFAN 回合被终止，其实腿在跟；只看骨盆系，触发时只有 9% 超过 0.5 m。全局漂移仍由 base_xy_too_far（0.5 m）管。

#### FingerGrasp 触发距离放宽到 15 cm（43a2668）
- 原因：梯子参考的 IK 是按 24 自由度腕部胶囊做的，DH116S 手的抓握中心要再往外约 18 cm，参考标注握杆的帧里抓握中心离横杆中位 11–12 cm，1 cm 的触发距离 0% 能触发。根本修复（按抓握中心重新 pin）还没做。

#### Mixamo 梯子 FBX 重定向（333228a、63094ea、f856273、c3c2dda、ad09721）
- 改动：4 个 Mixamo FBX → GLB → hhtools 50 Hz NPZ → RP1；`rest_prepend.py` 用真正的静止姿态做源姿态（原来手肘约 50° 太直）；`calib_glb_hinge.py` 修正大臂旋转；`hip_bend_preset.py` 让 RP1 用髋前倾代替缺失的腰俯仰（躯干前倾误差从 ±16–24° 降到 ±1.4°）。
- 产物：`4090-9:/data/miku/datasets/acp_rp1_work/ladder_mixamo/`，原始 FBX 现在在 `raw/mixamo_ladder_fbx_20261130/`。

#### add urdf（3990c06）
- 用户提交，内容见该 commit。

### 2026-11-29

#### DH116S 手指抓握 FingerGrasp（7e2e78e、879b69d、76d1d83、98aaa58、9e87efb、73190e8、58984c4、9fd4f9a）
- 改动：生成 RP1 24 自由度 + DH116S 手的模型和单独的手 XML；梯子数据 v8 按抓握中心 pin 手；FingerGrasp 把手焊接到腕部，抓握中心接近参考握的横杆时闭合、参考松手时张开（高增益，二值抓握）；回放记录手指指令和弯曲；hand_reach_check 比较手和腕部胶囊的穿模；finger_physics_test 台架测试（2–20 kg 悬挂都能抓住）。
- 开关 / 默认：`ACP_GRASP=finger`，默认不开。

#### 外力抓握（f283b21、02361b6、30d8ee5、b34f115、94ebe5b）
- 改动：RP1 手是胶囊，只能推不能拉。`tasks/acp/grasp.py` 在每个物理子步前用 xfrc_applied 加一个限幅弹簧阻尼（k 10000 N/m、单手 ≤ 250 N）：参考手标签在、且手在那根杆 4 cm 内、速度 < 0.5 m/s 时吸附；标签关/换杆/被拉开 > 6 cm 时松开。日志 `grasp/*`；回放和渲染能画出抓握和握力；mount_feasibility 加 graspcap 模式。
- 原因：拉不住横杆是 Stage 1 爬梯失败的最大原因。
- 开关 / 默认：94ebe5b 改为默认关（当时打算用手指抓握替代），`ACP_GRASP=1` 开；12-02 由 0bf7a10 改回 RP1 默认开。

#### LAFAN 障碍物还原（4343d27、462f397、c964a4d、5d7ae7b）
- 改动：从 RP1 动作反推 LAFAN obstacles take 里的障碍物（lafan_v5），并做对比渲染。
- 结果：用户 11-30 决定不用，LAFAN obstacles 类直接剔除（见 v8）。

#### 梯子数据 v6–v7 和训练集 v4（cfb78f3、746d08b、4203713、4311957、cdd96b0、5e9ff0b、a92610a、2050413、f57cddb、eb30600、ede5b77、4324d3a、0b7ddec、e34c2d6、6ef3e98、b2a36ad 等）
- 改动：梯子顶部加平台和跨上平台的动作（ladder_v2，43 段，7 组倾角），`MOTION_FOLDER` → `..._amassstairs_v4`；v6/v7 修了换手重叠、脚在横杆上方、膝盖靠弯腿而不是转大腿躲横杆、第一根横档放到 0.15–0.22 m 等；新增 ladder_qa、mount_feasibility（逆动力学可行性）、feas_report、render_compare 等检查工具。
- 原因：v1 的梯子爬到顶就结束，没有登顶；v5 的手经常悬空、膝盖穿杆、第一根横档在膝盖高度。

#### 重定向跳帧修复（407e23f、867e23f、7302477、61f8f25、ecfbc63、c4aeb3b、6e24600）
- 改动：`fix_start_glitch` 检查/裁掉片段开头的重定向预热（第 0→1 帧跳变）；`repair_glitch_frames` 修整段中的单帧尖峰和支撑脚瞬移（钉住支撑脚 + 插值 + 慢启动，可选不用 IK）；`compare_videos` 对比修复前后；`merge_datasets --link/--exclude`、`split_holdout --takes-from` 让新版本数据保持同样的留出 take。
- 原因：reset 用起始帧的参考速度，开头跳变会把机器人一开局踢飞（KIT 梅花桩去掉前 6 帧后成功率 0.03 → 0.68）；EKUT 片段中间也有 hhtools 求解器造成的跳帧。
- 结果：生成训练集 v5–v7（未定稿），最后形成 v8。

#### 失败回放和分析工具（26b2719、403f438、a967ca1、1634502、0ba2449、8f2b099、1e6714a、367d661、695d72c）
- 改动：`replay_episodes`（`--free` 只在摔倒时结束、`--start-times` 从片段中间开始、`--extra` 记录接触力/力矩等）和 `render_replay`（终止误差、局部窗口、俯视、误差分解）；`foot_error` 把 foot_pos_too_far 拆成全局漂移/局部姿态/高度，并算"换一种终止规则会有多少成功"。
- 原因：需要看清 Stage 1 的失败是怎么发生的。

#### Stage 2 planner 回放显存上限（428efb1）；eval_tracker 只加载策略（b620f36）
- 改动：planner 回放每个片段一个环，1307 段 RP1 片段在 Stage 2 涨到 24 GiB，在第 1001 次迭代切换策略图时 OOM；改成 fp16 存储 + `planner_ref_budget_gb`（默认 4 GiB）+ 释放旧图显存。eval_tracker 的 paper 模式关了 DR，读 sidecar 会报错，改为只加载 actor。
- 验证：5090D-3 测试通过，启动日志里有 `rings x 1622 samples ... = 4.00 GiB`。

### 2026-11-28

#### 高度图建图用 4 个线程（524ba19）
- 改动：build_heightmap 的线程数从 CPU 核数改成 4。
- 原因：128 线程时 GIL 争用让速度降到约 16k 射线/s，RP1 Stage 3 第一次建图超过 100 分钟；4 线程约 140k/s，约 12 分钟。结果不变。

#### reset bins 按片段权重采样（8df1030）
- 改动：RP1 Stage 1/2 的 ReturnSampler 按片段权重分配采样（`return_clip_weights`）；日志按来源数据集统计。
- 原因：原来的 bins 忽略了片段权重，各来源按时长被采样：v3 里 LAFAN 占约 79% 的起点（应为 22.7%），梯子/梅花桩/parkour/平衡木各只有 2–3%。

#### train_pipeline.sh 和 SIGTERM 存 checkpoint（a2c7a06）
- 改动：收到 SIGTERM 时在本次迭代结束后存 model 和 acp_state 再退出；`train_pipeline.sh` 把 Stage 1 → 2 → 3 串起来，重跑同一目录会跳过已完成阶段、从最新 checkpoint 续。
- 原因：训练要能被挤走后迁移、续训。
- 验证：5090D-4 冒烟（60/30/30 次迭代，中途 SIGTERM 续训）通过。

#### 留出集拆分、ACP_DATASET、eval_goal（98b8d48、b41f9ee、65664e1）
- 改动：`split_holdout.py` 每个来源按 take 留出约 15%，训练部分按来源重新缩放权重；G1/RP1 任务读 `ACP_DATASET` 环境变量（不设则用 MOTION_FOLDER）；`eval_goal.py` 按地形类型 × 等级统计 Stage 3 到达目标的成功率（paper/robust 两种模式）。
- 原因：要测泛化（是否在记轨迹），并能在不改代码的情况下换数据集训练/评测。

#### 逐个加入数据来源（4227bb9、fdd219d、3f23f5b、c839ab5、232f5c9、62667e4、ca7c3cf、0b76229、0b49f00、bb29527、5ff45ca、63c6b9a、04503ec、db55c1f、1979aeb、1ef9f90、d106aec 等）
- 改动：训练集依次加入梅花桩 stepstones_v1、getup_v1（后来不训练）、LAFAN（30%）、梯子 ladder_v1（32 段）、平衡木 beam_v1/v2、AMASS 开放式楼梯 amass_stairs_v2；`db55c1f` 重新平衡各来源占比（amass_stairs 10.6、LAFAN 22.7、box50 6.1、stepstones 15.2、stairs 4.5、beam 10.6、ladder 15.2、parkour 15.2%）；`split_lafan` 把 LAFAN 整条 take 切成 4.9–26.7 s 的片段（Stage 3 要求片段短于 120 s 回合）。最终 `..._amassstairs_v3`（1307 段）。
- 原因：从只有箱子撑越扩展到多种地形。每一版的详细组成见 `docs/datasets/training_mix.md` 和各场景文件。

### 2026-11-27 及以前

#### RP1 Stage 3、PartyMimic 数据转换、parkour+box50+stairs（11-27：5dbd3e4、8948eb1、aa95b35、2773074、2c50320、691601f）
- RP1 Stage 3 任务（`Instinct-ACP-Stage3-RP1-v1`），Stage 3 代码改成按机器人取尺寸和连杆名；`partymimic_to_acp` 把 I-supermimic 的 RP1 片段（带还原的箱子）转成 ACP 格式；`merge_datasets` 合并多个数据集；训练集变成 parkour + box50 + stairs_v1。check_stage3 在 4090-4 通过。

#### 高度扫描软边梯度（11-26：88402a8）
- 精确射线扫描对水平位置没有梯度；`--agent.scan-soft-gradient w` 用 ±w/2 处的中心差分给梯度，数值不变。默认关。

#### 移植到 RP1（11-15～11-16：f2ed191、f8ef11d、6236f31、940539f、6517984、768025f、78cd6dc、ad3efef、41f7fcc、a3e335e）
- RP1 24 自由度模型（模型文件按固定提交下载，不进仓库）、按机器人的连杆名配置（robot_profile）、RP1 Stage 1/2 任务、SuperMimic runner 支持任意关节数；扫描 STL 转盒子地形、腿部/手臂 IK 修穿模、R2R 转换；训练集换成 hhtools parkour 箱子撑越 parkour_v1。

#### ACP 复现（11-05～11-12：9e0a58e、3bbb0d8、8e88009、dffed02、4846ba9、9573809、171e83c、b7ed7ac 等）
- ACP 的 MDP、planner、SuperMimic runner 和脚本；对齐官方 HybridRobotics/supermimic（世界模型、Muon 优化、critic、软终止、ReturnSampler），CUDA graph 加速；默认配置即推荐配置，`instinct-train <任务>` 一条命令训练。

#### SuperMimic 世界模型训练器（10-23～10-30：f91daa6 至 03563ee）
- 感知 shadowing 任务用 SuperMimic（世界模型 + 想象 BPTT，不用 PPO）训练；视觉有 latent 和 render 两种方法（render 用 mujoco_warp 光线投射渲染预测状态的深度图），8000 次迭代成功率约 95–97%。

---

## 二、训练 / 评测记录

#### progress_g1_v24_s3：goal_progress γ = 1 + 修正价值上界后的 Stage 3 全量重训，cdist / nocdist 两路（12-05 17:49 起，4090-48-4 GPU3 / GPU0）
- 代码：`80d124e`（`acp_reconstruct`）。服务器固定 worktree `/data/miku/work/InstinctMJ-progress-g1`（分离 HEAD，训练期间不动；RP1 模型读 `~/rp1_resources/acp_rp1`，worktree 里没有副本）。
- 数据：混合 v24。起点：gripsoft_term v24 两路 Stage 2 的 `model_10000.pt`（`/data/miku/runs/ckpt/gripsoft_term_v24_s2/{cdist,nocdist}/`），和 progress_v24_s3 相同。
- 两个 run（只跑 Stage 3，seed 1，2048 个环境，10000 次迭代，每 500 次存盘）：

  | run（launch 日志名） | 卡 | 启动 | contact_target_dist | `--agent.experiment-name` |
  |---|---|---|---|---|
  | `progress_g1_v24_s3_cdist` | GPU3 | 17:49:50 | 开（默认） | `rp1AcpStage3V1_progressg1_v24_cdist` |
  | `progress_g1_v24_s3_nocdist` | GPU0 | 17:49:50 | 关（`ACP_CONTACT_DIST=0`） | `rp1AcpStage3V1_progressg1_v24_nocdist` |

- 开关：除上表外全是默认：`ACP_S3_PROGRESS=3000`、`ACP_S3_PROGRESS_GAMMA=1`（本次要验证的）、`ACP_GRASP=policy`、连续握力开、`ACP_GRIP_EFFORT=-0.5`、`ACP_ARM_POSTURE` 默认权重、Stage 3 保留回放 20 %。
- 启动方式：接替 progress_v24_s3 的两张卡，中间不让卡空出来（服务器脚本 `/data/miku/runs/chain/progress_handover.sh`）：新 run 先在同一张卡上启动，等它的进程出现在卡上（约 0.5 GB，旧 run 约 43 GB，卡 49 GB）再给旧 run 发 SIGTERM；旧 run 15 s 内存完 `model_3799.pt` 退出，两张卡全程只有自己的进程。
- 验证什么：进度项变成纯进度差后，梯子（和高台阶）的 `terrain_level` 能不能离开 0、goal 评测里梯子是否不再全是 15 s 超时；其他地形不比对照差。
- 对照：`rp1AcpStage3V1_gripsoft_term_v24_{cdist,nocdist}`（a93ac8a，无 goal_progress，跑满 10000 次）；`rp1AcpStage3V1_progress_v24_{cdist,nocdist}`（γ 0.99，只到 it 3799）。相对 gripsoft_term 还多了 66076e9（arm_posture 豁免规划器手部目标），不是严格单变量。
- 日志：`/data/miku/runs/launch/progress_g1_v24_s3_{cdist,nocdist}.log`；产物：`/data/miku/work/InstinctMJ-progress-g1/logs/instinct_rl/<experiment-name>/`。
- 结果：待补。
- 结论 / 后续：待补（跑完后做 goal / clip / 梯子评测）。

#### progress_v24_s3：goal_progress 下的 Stage 3 全量重训，cdist / nocdist 两路（12-05 15:27 起，4090-48-4 GPU3 / GPU0）
- 代码：`051f469`（`acp_reconstruct`，= ef086b1 的 goal_progress + NameError 修复）。服务器固定 worktree `/data/miku/work/InstinctMJ-progress-run`（分离 HEAD，训练期间不动；调试用另一个 worktree `InstinctMJ-progress`）。
- 数据：混合 v24（`/data/miku/datasets/acp/..._amassstairs_v24`）。起点：gripsoft_term v24 两路 Stage 2 的 `model_10000.pt`（从 4090-48-1 拷到 `/data/miku/runs/ckpt/gripsoft_term_v24_s2/{cdist,nocdist}/`，各带 `acp_state_10000.pt`、`params/`、`git/`）。
- 两个 run（只跑 Stage 3，`Instinct-ACP-Stage3-RP1-v1`，seed 1，2048 个环境，10000 次迭代，每 500 次存盘）：

  | run（launch 日志名） | 卡 | 启动 | contact_target_dist | `--agent.experiment-name` |
  |---|---|---|---|---|
  | `progress_v24_s3_cdist` | GPU3 | 15:27:28 | 开（默认） | `rp1AcpStage3V1_progress_v24_cdist` |
  | `progress_v24_s3_nocdist` | GPU0 | 15:27:34 | 关（`ACP_CONTACT_DIST=0`） | `rp1AcpStage3V1_progress_v24_nocdist` |

- 开关：除上表外全是默认：`ACP_S3_PROGRESS=3000`（本次要验证的新项）、`ACP_GRASP=policy`、连续握力开、`ACP_GRIP_EFFORT=-0.5`、`ACP_ARM_POSTURE` 默认权重（-2，含 66076e9 的规划器手部目标豁免）、Stage 3 保留回放 20 %。
- 启动方式：卡被别人的短任务反复占用，`fleet/launch.sh` 来不及，改用服务器上的守候脚本 `/data/miku/runs/chain/progress_watch.sh`（每秒查一次，一张卡连续两次"没有进程、显存 < 600 MiB、利用率 < 10 %"才用，不碰有别人进程的卡），启动后两张卡上都只有自己的进程。
- 验证什么：加了 3D 势函数后梯子（和高台阶）的 `terrain_level` 能不能离开 0、goal 评测里梯子是否不再全是 15 s 超时；平地 / 其他地形的速度和成功率不能比旧 run 差。
- 对照：`rp1AcpStage3V1_gripsoft_term_v24_{cdist,nocdist}`（a93ac8a，同一批 Stage 2 checkpoint、同样 10000 次，无 goal_progress）。除 goal_progress 外，新 run 还多了 66076e9（arm_posture 豁免规划器给了手部目标的手臂），不是严格单变量。
- 注意：启动时 `check_stage3` 的 env / 想象对拍还没跑完（用户要求先占卡启动），对拍结果见改动记录里 goal_progress 一节；对拍不过就停掉重跑。
- 对拍结果（16:39）：`goal_progress` 相对差 0；16:07 那次唯一的失败项 `track_planned_contact`（0.251）是对拍脚本没带冻结落点，和本次改动无关、不影响训练，补上后 `check_stage3` 全部通过（见改动记录第一节）。两个 run 不用停。
- 日志：`/data/miku/runs/launch/progress_v24_s3_{cdist,nocdist}.log`；产物：`/data/miku/work/InstinctMJ-progress-run/logs/instinct_rl/<experiment-name>/`。
- 中途快照（it 2210，约 17:05，tensorboard 最近 5 个点的均值，**不是结果**；对照是旧 run 在同一迭代数的值）：

  | run | 梯子等级 | 平均等级 | stairs_up | walled_stairs_up | 想象 move2goal | standatgoal | goal_progress |
  |---|---|---|---|---|---|---|---|
  | progress cdist | 0.00 | 4.99 | 5.70 | 4.48 | 31.4 | 8.31 | −16.4 |
  | progress nocdist | 0.00 | 5.12 | 6.18 | 5.40 | 31.6 | 8.56 | −16.6 |
  | gripsoft_term cdist（对照） | 0.00 | 5.14 | 6.68 | 5.80 | 31.2 | 8.27 | – |
  | gripsoft_term nocdist（对照） | 0.00 | 5.16 | 6.71 | 5.53 | 31.1 | 8.34 | – |

  到这一步梯子等级还是 0，其他地形和对照差不多（上楼梯两项略低，还在单次波动范围内，不下结论）。
- 结果：没跑完。12-05 17:50 两路都停在 it 3799（SIGTERM 后正常存盘 `model_3799.pt`），被 progress_g1_v24_s3 取代。停止时（it 3790，tensorboard 最近 5 个点的均值）：

  | run | 梯子等级 | 平均等级 | stairs_up | walled_stairs_up | 想象 move2goal | standatgoal | goal_progress |
  |---|---|---|---|---|---|---|---|
  | progress cdist | 0.00 | 5.70 | 7.03 | 6.23 | 32.4 | 7.72 | −15.3 |
  | progress nocdist | 0.00 | 5.77 | 7.53 | 6.94 | 32.2 | 8.00 | −15.6 |

- 结论 / 后续：γ = 0.99 的势函数形式到 it 3799 梯子等级一直是 0，进度项均值一直是负的（约 −15.5）；没有跑完，不能说它最终学不会梯子。改成 γ = 1 重跑（80d124e，上一节）。checkpoint（`model_*.pt`、`acp_state_*.pt`，共 1.6 G）12-05 18:10 按用户要求删除（4090-48-4 的 `/data` 只剩 13 G），不能再续训或评测；tensorboard 曲线、`params/`、`git/` 留在 `/data/miku/work/InstinctMJ-progress-run/logs/instinct_rl/rp1AcpStage3V1_progress_v24_{cdist,nocdist}/`（各 9 M）。

#### gripsoft_term：连续握力 + 握力消耗 + Stage 1 同事终止条件，Stage 1 全量训练（12-04 21:09 起，4090-48-1 GPU5 / GPU6 / GPU7）
- 代码：`a93ac8a`（`acp_reconstruct`，含 2c7dbd3 / 8d4a2c9 的连续握力和握力消耗、26ef9ef 的 Stage 1 终止条件）。服务器 worktree `/data/miku/work/InstinctMJ-gripsoft-term`（分离 HEAD，除未跟踪的 `MUJOCO_LOG.TXT` 外干净）。`fleet/launch.sh --mode train` 启动，只跑 Stage 1（`Instinct-ACP-Track-RP1-v1`），seed 1，4096 个环境，每 500 次迭代存盘。
- 三个 run：

  | run（launch 日志名） | 卡 | 启动 | 数据 | contact_target_dist | 迭代 | `--agent.experiment-name` |
  |---|---|---|---|---|---|---|
  | `gripsoft_term_v24_s1_cdist` | GPU5 | 21:08:53 | 混合 v24（`..._amassstairs_v24`） | 开（默认） | 30000 | `rp1AcpTrackV1_gripsoft_term_v24_cdist` |
  | `gripsoft_term_v24_s1_nocdist` | GPU6 | 21:09:11 | 混合 v24 | 关（`ACP_CONTACT_DIST=0`） | 30000 | `rp1AcpTrackV1_gripsoft_term_v24_nocdist` |
  | `gripsoft_term_ladderonly_s1_long` | GPU7 | 21:09:28 | `exp_v24_ladder_only`（只有梯子） | 开（默认） | 15000 | `rp1AcpTrackV1_gripsoft_term_ladderonly_long` |

- 开关：除上表外全是默认：`ACP_GRASP=policy`、`ACP_GRASP_SOFT` 开（连续握力）、`ACP_GRIP_EFFORT=-0.5`、`ACP_STAGE1_TERMS=1`。
- 日志：`/data/miku/runs/launch/<run 名>.log`；产物：`/data/miku/work/InstinctMJ-gripsoft-term/logs/instinct_rl/<experiment-name>/`。
- 验证什么：连续握力和握力消耗在 Stage 1 新终止条件下，是否让手不再一直握死、梯子能不能爬（看 `held_of_eligible`、握力、`at_cap` 和梯子失败占比）；v24 上有 / 无 `contact_target_dist`；梯子专练一路单看梯子。
- 对照：旧硬开关的 `rp1_gpolicy_{cdist,nocdist}_s1`（4078904，v23，旧终止条件，数字见 12-04「RP1 连续握力与握力消耗」一节）。数据集、终止条件和握法三处都不同，不是单变量对照；只有同一设置下的 cdist 对 nocdist 是干净对照。
- 日志里 `ladder it N …` 一行的含义：`term` = 梯子片段已结束回合中以失败结束的占比（各梯子族取平均，越低越好）；`eligible` = 参考手标签为"握"的手-步占比；`held_of_eligible` = 其中实际握住的占比；`force` = 握住时的平均握力（N）；`at_cap` = 握力顶到上限的占比；`slips/held` = 滑脱 / 握住（`grasp/slips_per_held`）。
- 中途快照（12-04 23:30，已跑约 2.3 h，**不是结果**）：

  | run | it | ladder term | eligible | held_of_eligible | force | at_cap | slips/held |
  |---|---|---|---|---|---|---|---|
  | v24 cdist | 11360 | 0.850 | 0.175 | 0.694 | 150 N | 0.377 | 0.0005 |
  | v24 nocdist | 11260 | 0.747 | 0.214 | 0.518 | 117 N | 0.359 | 0.0007 |
  | ladderonly long | 12390 | 0.448 | 0.623 | 0.647 | 113 N | 0.306 | 0.0008 |

- 后续阶段：两路 v24 的 Stage 1 跑完后接着跑了 Stage 2（12-05 03:16 / 03:18 起，GPU5 / GPU6，10000 次，07:01 结束，`rp1AcpStage2V1_gripsoft_term_v24_{cdist,nocdist}`）和 Stage 3（07:02 起，10000 次，11:08 / 11:13 结束，`rp1AcpStage3V1_gripsoft_term_v24_{cdist,nocdist}`）。Stage 3 还没评测。
- 训练日志末 500 次迭代的均值（tensorboard，`logs/eval/gripsoft_term_v24_s2_m10000/tb.json`）：

  | | S1 cdist | S1 nocdist | S2 cdist | S2 nocdist |
  |---|---|---|---|---|
  | 梯子失败占比（`sim/terminated_fraction/ladder_v5`） | 0.383 | 0.496 | 0.369 | 0.425 |
  | `grasp/held_of_eligible` | 0.623 | 0.579 | 0.233 | 0.214 |
  | 握力 `grasp/force_mean_N` | 115 N | 124 N | 61 N | 61 N |
  | `grasp/at_cap_frac` | 0.300 | 0.374 | 0.445 | 0.472 |
  | `grasp/close_cmd_frac` | 0.194 | 0.126 | 0.075 | 0.053 |

  S1 和 S2 的失败集不同（Stage 1 是同事的终止条件，高度差 0.25 m；Stage 2 是 1.0 m），第一行不能跨阶段比。`close_cmd_frac` 旧硬开关是 0.834 / 0.959。
- 结果（12-05 10:14–11:12，4090-48-1 GPU0–3，`eval_tracker --mode robust`，从片段开头起步，无 unfinished；S1 = m30000，S2 = m10000；`plan` = Stage2 任务读规划器接触，`ref` = Track 任务读参考接触，`置空` = `eval_tracker_targets.py none`；失败集都是 Stage 2 / 3 的评测失败集；脚本 `logs/eval/gripsoft_term_v24_s2_m10000/eval_gst.sh`）：

  全部 720 段 × 4 回合，成功率（括号内 strict）：

  | | cdist | nocdist |
  |---|---|---|
  | S1 参考接触 | 0.709 (0.357) | 0.687 (0.353) |
  | S2 规划器接触 | 0.685 (0.264) | 0.655 (0.257) |
  | S2 参考接触 | 0.686 (0.266) | 0.650 (0.260) |
  | S2 接触目标置空 | 0.626 (0.242) | 0.604 (0.235) |

  梯子 28 段 × 8 回合（224 回合），成功率（括号内 strict）：

  | | cdist | nocdist |
  |---|---|---|
  | S1 参考接触 | 0.871 (0.138) | 0.701 (0.121) |
  | S2 规划器接触 | 0.589 (0.000) | 0.549 (0.000) |
  | S2 参考接触 | 0.580 (0.004) | 0.518 (0.000) |
  | 梯子专练 S1 m15000（`gripsoft_term_ladderonly_s1_long`，只有 cdist 一路） | 0.826 (0.612) | – |

  - S1 梯子按梯型（cdist / nocdist）：lean20 0.688 / 0.604，lean25 0.844 / 0.594，lean25_s08 0.979 / 0.875，lean30 0.953 / 0.750。
  - 分来源成功率（S1 → S2 规划器接触，cdist）：下降的是 ladder 0.875 → 0.634、beam 0.750 → 0.518、lafan 0.981 → 0.877；上升的是 amass_stairs 0.696 → 0.736、box50 0.770 → 0.799、stairs 0.728 → 0.779、stepstones 0.750 → 0.838；climb_yzq 0.25 → 0.31、vault 0.21 → 0.17 仍然很低。（全量这一轮里梯子只有 112 回合，和上面 224 回合的那一行差几个点属于抽样波动。）
  - 接触目标置空（S2，cdist / nocdist）：总体掉 6 / 5 个点；ladder 0.634 → 0.321 / 0.536 → 0.161，box50 0.799 → 0.622 / 0.760 → 0.546，stairs 0.779 → 0.529 / 0.794 → 0.478；lafan、parkour、vault 基本不变。
  - 梯子回放（28 段 × 2 回合，每路 56 回合；`replay_episodes` 用任务自己的终止条件，S1 是 Stage 1 的 0.25 m 高度阈值）：S1 成功 51 / 56、40 / 56，S2 规划器接触 32 / 56、25 / 56，失败几乎都是 `base_pos_too_far`。成功回合里握住时的平均握力 S1 是 104 / 128 N，S2 是 34 / 46 N；S2 骨盆比参考平均低 0.20–0.23 m（成功）和 0.43–0.46 m（失败）。S2 参考接触的回放（3 / 56、0 / 56）是 S2 策略套 Stage 1 阈值的结果，和上表不可比。
  - 非梯子 12 段 × 2 回合的回放：S1 13 / 24、9 / 24，S2 规划器接触 13 / 24、13 / 24；梅花桩 5 段和 `pko001_low_01` 基本走完，`or_climb` 两段和 `beyond_reverse_vault` 全部失败。
  - `eval_gst.sh` 里的 "sc" 回放点了 v24 已删除的 `php_highclimb_run_forward_1.2s_step0.8s`，四个任务的这一步都报 `ValueError`（跟踪评测不受影响）；用 `gst2.sh` 换成 v24 里存在的 12 段重跑，Stage 2 的渲染用 `par.sh` 16 段并行。4090-48-1 没有 ffmpeg，并排对比用 `bin/ffmpeg` 软链到环境里的 imageio_ffmpeg 二进制（`sbs_par.sh`）。
- 结论：
  - 梯子在 Stage 1 能爬了：0.871 / 0.701，旧硬开关的 `rp1_gpolicy_{cdist,nocdist}_s1` 是 0 / 224。数据集、终止条件、握法三处都变了，不能归因到其中某一项。手也不再一直握死（`close_cmd_frac` 0.19 / 0.13 对 0.83 / 0.96）。
  - `contact_target_dist` 在梯子上有用：S1 高 17 个点（四种梯型都是 cdist 高），S2 高 4–6 个点；全量上高 2–3 个点。
  - Stage 2 在梯子上比 Stage 1 低约 30 个点，strict 为 0，握力约减半，骨盆落后于参考；规划器接触和参考接触结果一样，所以掉的这部分不是规划器的问题。全量上 Stage 2 只比 Stage 1 低 2–3 个点。
  - 这一版的 Stage 2 控制器在用接触目标：置空后梯子、箱子、楼梯各掉 18–38 个点。gpolicy_s23 的 Stage 2（nocdist）置空只掉 3 个点（0.637 → 0.606）。
  - 混合训练的 S1 梯子成功率（0.871）不低于梯子专练 m15000（0.826），但 strict 低很多（0.138 对 0.612），即四肢跟踪更松。
- Stage 3 m10000 的结果（12-05 11:20–13:56，4090-48-1 GPU 0–3）：
  - 目标地形（`eval_goal`，17 类 × 10 级 × 50 回合 = 8500 回合）：paper 总体 cdist 0.607 / nocdist 0.675，robust 0.578 / 0.641；去掉训练里没有的 getup 后 paper **0.645 / 0.717**、robust 0.614 / 0.681。gpolicy_s23 的同口径是 nocdist paper 0.643 / robust 0.580，**nocdist 高 7–10 个点，cdist 持平或略低**。
  - 分地形（paper，cdist / nocdist）：平台 1.00 / 1.00，上楼梯 0.93 / 0.96，下楼梯 1.00 / 1.00，墙梯上 0.72 / 0.78，墙梯下 0.97 / 0.99，上平台 0.97 / 1.00，缺口 0.89 / 1.00，箱子下行 1.00 / 1.00，不均匀攀爬 0.84 / 0.93，撑越 0.68 / 0.88；**梯子 0 / 0、getup 0 / 0**；平衡木 0.09 / 0.22，梅花桩 0.28 / 0.42，双石 0.04 / 0.13，离散平台 0.17 / 0.32。上箱台 nocdist 到 7 级还有 0.94（8 级 0.58），cdist 7 级 0.38、8 级 0.14。
  - 梯子为什么还是 0：0 级梯子地形上 100 % `goal_time_out`，最后距目标中位 2.18 m；`diag_ladder_s3.py`（60 s × 8 环境）里全程 `held=0`（一次都没抓住），骨盆峰值只上升 0.86 m，停在目标下方约 2.15 m。训练课程里梯子等级全程 0，`grasp/goal_held_frac` 末 500 次 0.068（cdist）/ 0.024（nocdist）且仍在下降。
  - 训练曲线（末 500 次迭代）：平均地形等级 6.02 / 6.15（平衡木 0.40 / 0.39，梅花桩 1.95 / 2.52，双石 0.002 / 0.048，离散平台 0.92 / 1.44，上箱台 6.23 / 7.07）。
  - 片段口径（`eval_tracker --mode robust`，720 段 × 4）：参考接触 S3 为 0.632 / 0.630（strict 0.266 / 0.267），规划器接触 0.626 / 0.628（strict 0.263 / 0.272）；比 Stage 1（0.709 / 0.687）低 6–8 个点，比 Stage 2（0.685 / 0.655）低 2–6 个点。分来源（规划器接触）：梯子 0.366 / 0.027，平衡木 0.70 / 0.80，箱子 0.81 / 0.90，台阶 0.75 / 0.63，lafan 0.79 / 0.83；climb_yzq 0.26 / 0.31、vault 0.17 仍低。
  - 梯子 28 段 × 8（规划器接触）：cdist 0.348（survive 0.455），**nocdist 0.022**（survive 0.094）；按梯型 cdist lean20 / lean25 / lean25_s08 / lean30 = 0.29 / 0.31 / 0.44 / 0.36，nocdist 0 / 0 / 0.10 / 0。
  - 回放（28 段 × 2）与非梯子 12 段 × 2 已录，渲染按梯子 4 段 + 非梯子 12 段的第 0 回合。
  - 规律：**cdist 与 nocdist 在 S1 与 S3 上正好相反**——S1 梯子 cdist 好（0.871 对 0.701），S3 目标地形 nocdist 好（0.717 对 0.645），而 S3 梯子 cdist 远远好于 nocdist（0.348 对 0.022）。
  - 梯子学不会的一个直接原因是 Stage 3 里手部只剩惩罚：`track_grasp` 在 Stage 3 权重为 0（`apply_policy_grasp(stage3=True)`），`grip_effort` −0.5 所有环境都在，另加 `arm_posture`（默认 −2.0，只豁免"已经在接触"的手臂）把没有接触的手臂往默认姿势拉；见「改动记录」2026-12-05 一节。
  - 渲染：目标地形视频用 `render_goal`（17 类 × 3 级，48 段 / 路），回放视频用 `par3.sh` 16 段并行、并排对比用 `sbs_par.sh`（`bin/ffmpeg` 软链）。
- 产物：服务器 `/data/miku/runs/diag_gripsoft_term/`（JSON、`replay_{s1,s2plan,s2ref,s3plan}_{cdist,nocdist}/`、`videos_{s1,s2plan,s3}/{cdist,nocdist,sbs}`）；本地 `logs/eval/gripsoft_term_v24_s1_m30000/`（S1 的 JSON，`videos_s1_m30000/{cdist,nocdist,sbs}/` 各 16 段）、`logs/eval/gripsoft_term_v24_s2_m10000/`（S2 的 JSON、tb.json、脚本，`videos_s2plan_m10000/{cdist,nocdist,sbs}/` 各 16 段）和 `logs/eval/gripsoft_term_v24_s3_m10000/`（S3 的 JSON、目标地形 `videos_goal/` 各 49 段、回放 `videos_s3plan_m10000/{cdist,nocdist,sbs}/` 各 16 段）。视频是梯子 4 段 + 非梯子 12 段的第 0 回合。

#### gpolicy_s23：rp1_gpolicy_{cdist,nocdist}_s1 的 Stage 2 / 3 结果，Stage 3 是跟随规划器还是靠自己的扫描（12-04 分析）
- 代码 / 数据：4078904（worktree `/data/miku/work/InstinctMJ-gpolicy-4078904`），v23；两路 Stage 2 各 10000 次迭代跑完；nocdist Stage 3 10000 次跑完；**cdist Stage 3 在 CUDA graph 捕获时崩了**（`contact_target_distance` 里 `torch.as_tensor(axis_weights)` 是从主机的拷贝，capture 时不合法），没有留下 checkpoint，`8d4a2c9` 已修，但没重跑。
- 训练曲线（tensorboard，10000 次迭代）：

  | | S2 cdist | S2 nocdist | S3 nocdist |
  |---|---|---|---|
  | 规划器 occ_acc / top1_err [m] | 0.957 / 0.183 | 0.955 / 0.178 | 0.958 / 0.160 |
  | 规划器 replay 正样本率 | 0.147 | 0.152 | 0.167 |
  | 梯子：目标有效率 / 握住比例 | 0.104 / 0.342 | 0.067 / 0.478 | 0.038 / 0.568 |
  | 每回合终止比例 / 回合长 | 0.49 / 129 步 | 0.47 / 129 步 | 0.42 / 402 步 |

  - 两路 Stage 2 里梯子片段都以 `base_pos_too_far` 结束（0.76 / 0.75），即规划器给的足部目标也带不动爬梯。
  - Stage 3 课程地形等级（0–9，训练 arena）：平台 / 楼梯 / 墙梯 / 缺口 / 上箱台等 9 种到 8–9 级；`box_ascent` 卡在 6.2（7–9 级成功率 ≈ 0）；beam 0.45 级、pallets 2.7、discrete_platforms 1.1、double_stones 0.04；**ladder 全程 0**（`stumble_train_true_rate/ladder` 0.094，是摔倒头最活跃的地形）。
- 同口径跟踪评测（`eval_tracker --mode robust`，全部 809 条片段从片段开头 × 4 回合，无 unfinished；S1 = m30000 读参考接触，S2 / S3 = m10000，`plan` = Stage2 任务读规划器接触，`ref` = Track 任务读参考接触，即纯控制器）：

  | | cdist | nocdist |
  |---|---|---|
  | S1 参考接触 | 0.676 (strict 0.316) | 0.652 (0.304) |
  | S2 规划器接触 | 0.612 (0.259) | 0.637 (0.231) |
  | S2 参考接触 | 0.604 (0.248) | 0.630 (0.235) |
  | S3 规划器接触 | – | 0.596 (0.231) |
  | S3 参考接触 | – | 0.586 (0.238) |
  | S1 接触目标置空 | – | 0.574 (0.209) |
  | S2 接触目标置空 | – | 0.606 (0.216) |
  | S1 足部目标后移 15 cm | – | 0.656 (0.290) |
  | S2 足部目标后移 15 cm | – | 0.615 (0.222) |

  - 从 S2 开始，**规划器接触和参考接触几乎一样**（nocdist 0.637 对 0.630），说明 Stage 2/3 的控制器已经不靠参考接触；Stage 3 比 S2 掉 4 个点，主要掉在 amass_stairs / beam / stepstones，box / stairs 反而更好。
  - 规划器接触下的分来源成功率（nocdist，S1 / S2plan / S3plan）：amass_stairs 0.775 / 0.840 / 0.710，box50 0.796 / 0.812 / 0.855，stairs 0.882 / 0.713 / 0.846，lafan 0.963 / 0.849 / 0.814，stepstones 0.865 / 0.885 / 0.784；ladder 三轮都是 0，climb_yzq 0.21–0.23，vault 0.17–0.21。
  - 足部迈步（机器人 / 参考的落脚次数）：S1 1.2–1.7，S2/S3 1.5–2.6，即 Stage 2/3 明显比参考多迈步（跟踪靠密集小步）。
- 目标地形评测（`eval_goal`，nocdist S3 m10000，16 类 × 10 级 × 100 回合 = 17000 回合）：paper 总体 **0.643**（去掉训练里没有的 getup），robust 0.580；16 个训练过地形 paper 0.683 / robust 0.616。ladder 0（1.0 `goal_time_out`，最靠近目标也只有 2.2 m），beam 20.6 %（fall 79 %），double_stones 6.3 %，discrete_platforms 30.0 %，pallets 39.5 %；`box_ascent` 7/8/9 级 = 16 / 0 / 0 %，和训练课程卡在 6.2 一致。
- 规划器依赖实验（`eval_planner_use.py`，nocdist S3 m10000，paper，16 类 × 10 级 × 25 回合 = 4000 回合 / 项，同一 seed；地形集与 eval_goal 相同）：

  | 干预 | 成功率 | 相对基线 |
  |---|---|---|
  | 规划器（基线） | 0.644 | – |
  | 接触目标全置零 | 0.628 | −1.6 pt |
  | 只删足部目标（= 全置零） | 0.627 | −1.7 pt |
  | 只留足部目标（= 基线） | 0.643 | 0 |
  | 只删肘 / 腕目标 | 0.642 | −0.2 pt |
  | 只留肘 / 腕目标 | 0.627 | −1.7 pt |
  | 用别的环境的指令 | 0.635 | −0.9 pt |
  | 足部目标前移 / 后移 15 cm | 0.637 / 0.587 | −0.7 / −5.7 pt |
  | 足部目标左移 / 右移 15 cm | 0.651 / 0.626 | +0.7 / −1.8 pt |
  | 策略扫描换成骨盆下一格（规划器仍读真扫描） | 0.480 | **−16.4 pt** |
  | 扫描换成骨盆下一格 + 目标全置零 | 0.424 | **−22.0 pt** |

  - 分地形：抹掉扫描后 stairs_up 0.91→0.56、gap 0.91→0.52、vault 0.84→0.57、box_ascent 0.71→0.35、uneven_climb 0.95→0.61；platform 0.97→0.78 但 walled_stairs_down 0.98→1.00、walkup_platform 0.98→0.97 基本不降。
  - 落脚跟随（=`shift` 后落脚点平移量 / 0.15 m，1 = 跟着目标走）：x 前移 −0.06~−0.09、x 后移 −0.11，y 左移 +0.02~+0.05、y 右移 +0.02~+0.08，**方向大多相反**，即脚几乎不跟规划器给的足部目标走。基线里落脚点本身比规划器目标滞后约 7 cm（lag 3 步）/ 2.5 cm（lag 8 步）。
  - 规划器给的手部目标在目标地形里几乎从不出现（有效率：踝 0.63 / 0.71，腕 0.01，其他 0），因为只有梯子有横杆可抓，而 Stage 3 在梯子上 0 成功——同事说的"规划器作用集中在手部"在我们的 Stage 3 目标地形上无法复现，反过来是**规划器整体几乎没作用**。
- 结论 / 后续：**我们也有这个问题，而且比同事说的更彻底**。Stage 3 过地形主要靠策略自己的 9×7（0.8 × 0.6 m）高度扫描 + 目标奖励，规划器整体只值约 1.6 个点（全在足部目标上，手部 0.2 个点），而且脚并不真的跟随规划器的足部目标；错误的规划器输出反而会明显拉低（后移 15 cm −5.7 pt，gap 0.91→0.54）。Stage 2 时控制器就已经不太依赖接触目标（规划器 vs 参考 0.637 vs 0.630），Stage 1 才是真的在用（置空 −7.8 pt，但足部目标后移 15 cm 不降反升，0.652→0.656，说明它用的也是"有没有接触 / 落在哪"这类粗信息，不是精确跟随）。这与 v23/v24 里梯子一直 0、规划器在梯子上也带不动是同一件事。
  - 可能的方向（未做）：① 加大 Stage 2 的 `eta` 比例 / 只在规划器有效的片段（梯子、攀爬、越障）上退火到 1，让 Stage 3 必须用规划器；② 缩小或去掉跟踪器的扫描（回到 5×3 之类）并在 Stage 3 给扫描加遮挡 / 延迟，断掉端到端通路；③ 在目标地形里加必须抓握的障碍（否则手部规划器没有检验场景）；④ 评测里直接把规划器摘掉，量"纯控制器 + 目标奖励"的差距作为这条通路的常规健康指标。
- 产物：服务器 `/data/miku/runs/launch/{rp1_gpolicy_*_s1,eval_s23_*,pu_*,tt_nocdist}.log`、`/data/miku/runs/diag_gpolicy/s23/*.json`；本地 `logs/eval/gpolicy_s23/`（评测 JSON、训练日志、汇总脚本 `trk.py` / `parse.py` / `rep.py`、启动脚本）。

#### rp1_gpolicy_cdist_s1 / rp1_gpolicy_nocdist_s1：策略自己抓放，有 / 无 contact_target_dist（12-04 02:51 起，4090-48-1 GPU4 / GPU7）
- 代码：4078904（固定 worktree `/data/miku/work/InstinctMJ-gpolicy-4078904`）；数据：`ACP_DATASET=/data/miku/datasets/acp/..._amassstairs_v23`（从 5090D-4 拷来，1618 个文件）；迭代：30000 / 10000 / 10000（`train_pipeline.sh` 默认），seed 1，`fleet/launch.sh --mode train`。
- 开关：两路都是 `ACP_GRASP=policy`（默认）和其他 `ACP_*` 的默认值（`ACP_EVAL_TERMS` / `ACP_EVAL_Z` 开，`ACP_CONTACT_TARGET` / `ACP_PLANNED_CONTACT` = surface 等）。`cdist` 这一路 `contact_target_dist` 开（默认，-2/m，轴权重 1,1,2）；`nocdist` 这一路 `ACP_CONTACT_DIST=0`。
- 启动脚本：`/data/miku/runs/gpolicy/run_{cdist,nocdist}.sh`；流水线状态：`/data/miku/runs/gpolicy/rp1_gpolicy_{cdist,nocdist}_s1/`；日志：`/data/miku/runs/launch/rp1_gpolicy_{cdist,nocdist}_s1.log`。
- 选卡：用户要求优先用本组卡和公共卡。本组 5090D-17 是新机器，还没部署：Python 环境要从 NAS 拉，拉不到，这次没用（已建好 `/data/miku` 并放了 v23）。5090D-2 GPU2/4 在拷数据的空档里被别人占了。最后用公共区 4090-48-1 的空卡，48 GB 显存，Stage 3 不会像 24 / 32 GB 卡那样 OOM。
- 验证什么：策略自己控制抓放（世界模型里学抓和放）能不能让梯子往上爬；`contact_target_dist` 在这个设置下有没有作用。
- 结果（Stage 1 m30000，robust 评测，从片段开头起步，`logs/eval/gpolicy_s1_m30000/eval_s1.sh`）：

  | 地形 | cdist | nocdist |
  |---|---|---|
  | 梯子 28 段 × 8 | 0 / 224 | 0 / 224 |
  | 梅花桩 ss_*（37） | 0.85 | 0.89 |
  | or_climb（53） | 0.61 | 0.57 |
  | PHP high / lowclimb（各 40） | 0 | 0 |
  | climbing_up_down（9） | 0 | 0.08 |
  | stepping 族合计（170） | 0.376 | 0.371 |

  - 梯子回放 56 个全部以 `base_pos_too_far` 结束（中位 9.7 / 10.3 s，片段长 21.5 s）。骨盆最大上升 0.05 / 0.25 m，同期参考已上升 1.00 / 1.24 m。`held_of_eligible` 0.55 / 0.80。
  - PHP high / lowclimb 全部以 `base_xy_too_far` 结束。
  - 视频：`logs/eval/gpolicy_s1_m30000/videos_s1_m30000/{cdist,nocdist,sbs}/`：每个 arm 有梯子 2 段（典型的 lean25_R_101、nocdist 最好的 lean20_R_002）和梅花桩 / climb 10 段，外加 cdist | nocdist 并排对比。
- 结论 / 后续：自己抓放没能让梯子往上爬。nocdist 握得更好，也多爬了一点，但离参考还远。一个原因是采样器把梯子的占比压到了约 3 %。已改成时长先验并换 v24（梯子 20 %，去掉学不会的 PHP climb，见改动记录 642c666），待重训。
- 产物：服务器 `/data/miku/work/InstinctMJ-gpolicy-4078904/logs/instinct_rl/rp1Acp{TrackV1,Stage2V1,Stage3V1}_rp1_gpolicy_{cdist,nocdist}_s1/`

#### steps_v16_all：v16_unify 各阶段的迈步指标（12-03 19:40–20:37，4090-48-4 GPU7）
- 代码：评测脚本 `~/InstinctMJ` 的 `eval_tracker.py`（b26eac9），被评的代码 `6130c3d`（worktree `/data/miku/work/InstinctMJ-v16unify`，
  `PYTHONPATH` 指向它）；数据：`..._amassstairs_v16`（595 段）；开关：`ACP_CONTACT_TARGET=surface ACP_PLANNED_CONTACT=surface ACP_GRASP=1
  ACP_EVAL_TERMS=1 ACP_EVAL_Z=1`；`--task Instinct-ACP-Track-RP1-v1 --mode paper --num-envs 512 --episodes 4`，即全部 checkpoint 都用**参考**
  接触指令跑。checkpoint：Stage 1 30k；Stage 2 3k / 5k / 7k / 10k（η_rew 0 / 0.5 / 1 / 1）；Stage 3 10k。
- 验证什么：yzq 的两个发现在我们这里是否成立：Stage 1 不迈步（A.73），交接后迈步消失（A.82）。
- 结果（落地次数比，双脚着地 机器人/参考，成功率）：

  | 族（段数） | S1 30k | S2 3k | S2 5k | S2 7k | S2 10k | S3 10k |
  |---|---|---|---|---|---|---|
  | ladder（28） | 0.75, 0.82/0.58, 0% | 0.68, 0.89/0.59, 0% | 0.77, 0.85/0.59, 0% | 1.13, 0.78/0.59, 0% | 1.18, 0.69/0.58, 0% | 1.20, 0.59/0.58, 0% |
  | stairs（34） | 0.96, 0.68/0.35, 62% | 1.03, 0.64/0.34, 63% | 1.19, 0.55/0.34, 93% | 1.19, 0.60/0.34, 75% | 1.17, 0.59/0.34, 75% | 1.34, 0.54/0.34, 71% |
  | stepping（355） | 1.10, 0.83/0.63, 75% | 1.19, 0.81/0.64, 68% | 1.26, 0.80/0.64, 74% | 1.25, 0.82/0.64, 72% | 1.38, 0.79/0.64, 72% | 1.40, 0.77/0.63, 76% |
  | walk（178） | 1.00, 0.71/0.62, 98% | 1.08, 0.79/0.66, 65% | 1.11, 0.74/0.63, 91% | 1.63, 0.65/0.64, 82% | 1.47, 0.66/0.64, 83% | 1.84, 0.57/0.63, 91% |
  | 全部 | 1.03, 0.77/0.62, 78% | 1.10, 0.80/0.64, 63% | 1.16, 0.77/0.62, 77% | 1.43, 0.74/0.63, 72% | 1.40, 0.72/0.63, 72% | 1.61, 0.67/0.62, 76% |
- 结论：
  - A.73 在我们这里**部分成立**：Stage 1 和交接前的 Stage 2，各族双脚着地都多于参考，楼梯 0.68 对 0.35、梯子 0.82–0.89 对 0.58，
    梯子上落地次数只有参考的 0.68–0.77。平地较轻（0.71 对 0.62）。
  - A.82 **不成立**：η_rew 升到 1 后我们的落地次数反而增加（全部 1.03 → 1.61），双脚着地降到接近参考，Stage 3 的 walk 落地次数比
    1.84，更像小碎步，而不是不迈步。
  - 梯子在每个 checkpoint 都是 0%，交接后脚的统计已接近参考，说明梯子失败不只是"脚贴着不抬"。
- 产物：4090-48-4 `/data/miku/runs/eval_steps_v16/*.json`（5090D-3、4090-9 上有同一批 checkpoint 的副本）。

#### rp1AcpTrackV1_cdist_cdist（12-03 20:53 起，4090-48-1 GPU7）
- 代码：`4429f9f`（worktree `/data/miku/work/InstinctMJ-cdist`，从 4090-1 的 `InstinctMJ-cdist@8a7ddfc` 用 `git format-patch` + `git am`
  搬过来，缺的 RP1 资源文件——`robot_24dof.xml`、`meshes/`，这两个不进 git——从同机的 `InstinctMJ-ladonly` 复制补齐）；数据：
  `exp_v16_ladder_only`；从头训，4096 env（默认，没传 `--num-envs`）；开关：`ACP_CONTACT_DIST=1`（`contact_target_dist`，-2/m，
  轴权重 1,1,2，截断 0.5 m）、`ACP_GRASP=1`、`ACP_CONTACT_TARGET=surface ACP_PLANNED_CONTACT=surface ACP_EVAL_TERMS=1 ACP_EVAL_Z=1`；
  `start_cdist.sh cdist`；Stage 1。GPU 7 原来跑着 `ladonly_ppo`（见下面一节），已训了约 6.5 小时、3 亿步左右，结论已经清楚（PPO 挂得住但
  不往上爬），用户决定停掉腾卡，`kill -TERM` 后 4 秒内正常退出，显存立刻清空；用 `fleet/launch.sh 4090-48-1 7` 启动 cdist，没有等待
  窗口被别人抢走。
- 对照：`ladonly_acp`（见下面一节，GPU 1，同机，同数据集，同样 4096 env，`ACP_CONTACT_DIST` 不存在/关闭，其余开关一致）——两者唯一的
  已知差异是 `901bdf9`（cdist 的基）到 `de12c09`（ladonly_acp 的基）之间的几个中间提交（`move2goal`、`arm_posture` 等），但那些都是
  Stage 3 goal env 专用的改动，这条 Stage 1 ladder-only 训练不会用到，可以当作同一套代码只差 `ACP_CONTACT_DIST` 这一个开关。本地
  `ctrl`（`ACP_CONTACT_DIST=0`、4096 env，和 cdist 严格对齐）还没有单独起——先用 `ladonly_acp` 顶替对照，缺口是 `ladonly_acp` 这个
  worktree 没有 `contact_target_dist` 代码本身（权重 0 等价于没有这一项，不是同一份代码跑出来的"关"状态），需要时再补一个真正对齐的
  `ctrl` run。
- 验证什么：全身 L1 距离惩罚能不能让"该抬脚/该抓下一根横杆时却不动"的情况变少（根因见上面"新增 contact_target_dist"一节），能不能让
  梯子的爬升表现好于 `ladonly_acp`。
- 结果：刚起（it 50，world model 预热阶段 `pi`/`v`/`imag_r`/`surv` 仍是 nan，正常现象），`ladder eligible 0.62 held_of_eligible 0.60
  force ~142N`；1.88 it/s，显存 26.6 GB / 48 GB，GPU 利用率 80%。还没有到可以看爬梯指标的阶段。
- 中间检查（12-03 22:5X，双方都在 model_10000.pt，约 1/3 训练进度）：用 `replay_episodes.py` 直接量脚的世界坐标 z 高度（不是对参考的误差），
  3 条梯子片段（lean20/lean25/lean30）× 3 次重复、同 seed，取每只脚 0.8 s 滑窗内最大抬升。两脚合计平均 max_lift：`ladonly_acp`（无惩罚）
  0.186 m，`cdist`（有惩罚）0.294 m；`ladonly_acp` 有 5/18 次几乎不抬脚（0.06-0.08 m，"卡住"模式），`cdist` 没有（最低 0.142 m）；
  最难的 lean30 片段上 `ladonly_acp` 3 次只撑 567/80/234 步就终止，`cdist` 3 次都撑到 608-610 步。方向上和设计目标一致，但样本小
  （9 段×2 脚）、checkpoint 还早（1/3），不是最终结论。脚本：`/data/miku/runs/diag_ladder/foot_lift.py`；数据：
  `/data/miku/runs/diag_ladder/footcmp_{ladonly,cdist}_m10000/`（GPU0，空闲卡，不占用两边训练本身的卡）。
- 结果（12-04 03:10 前后，两边都在 Stage 1 it 30000 结束；同一个 `eval_ladonly.sh acp`，eval_tracker robust，28 段梯子 × 8 = 224 回合）：

  | run | survive | success | strict | 爬升 中位 (m) | 末端 z 误差 中位 (m) | 末端 xy 中位 (m) | pelvis_fall |
  |---|---|---|---|---|---|---|---|
  | ladonly m19000 | 0.196 | 0.000 | 0.000 | 0.43 | 1.00 | 0.68 | 0.04 |
  | ladonly m24000 | 0.451 | 0.049 | 0.018 | 0.63 | 0.77 | 0.66 | 0.09 |
  | ladonly m30000 | 0.549 | 0.384 | 0.241 | 0.72 | 0.70 | 0.51 | 0.10 |
  | cdist m15000 | 0.152 | 0.013 | 0.004 | 0.28 | 1.00 | 0.59 | 0.18 |
  | cdist m19000 | 0.353 | 0.299 | 0.138 | 0.59 | 0.77 | 0.54 | 0.22 |
  | cdist m24000 | 0.357 | 0.339 | 0.183 | 0.55 | 0.77 | 0.47 | 0.20 |
  | cdist m30000 | 0.536 | 0.522 | 0.268 | 1.00 | 0.01 | 0.19 | 0.18 |

- 结论：`contact_target_dist` 让爬梯**学得更早、终点更准**。m19000/m24000 时 cdist success 0.30/0.34，ladonly 0/0.05——ladonly 那时的
  survive 大多是"撑到片段结束但没爬上去"（clip_end_z_far 0.2–0.4）。到 m30000 ladonly 追上一部分（success 0.38），cdist 仍领先
  （0.52，末端高度误差中位 1 cm 对 0.70 m，即一半以上回合真到顶），strict 差距小（0.27 对 0.24）。代价：cdist 的 pelvis_fall 一直是
  0.18–0.22，ladonly 是 0.04–0.10，摔倒更多。限制：单 seed，对照是 `ladonly_acp`（不是严格对齐的 `ctrl`），只看了 Stage 1。
- 产物：`4090-48-1:/data/miku/runs/launch/rp1AcpTrackV1_cdist_cdist.log`；checkpoint
  `/data/miku/work/InstinctMJ-cdist/logs/instinct_rl/rp1AcpTrackV1_cdist_cdist/2026-12-03_20-56-07_rp1AcpTrackV1_supermimic_GPU7/`
  （m15000/16000/17000/19000/24000/30000 另存在 `/data/miku/runs/diag_ladder/cdist_ckpts/`）；评测
  `/data/miku/runs/diag_ladder/cdist_m{15000,19000,24000,30000}/`、`ladonly_m30000_acp/`。

#### ladonly_acp / ladonly_ppo（12-03 约 14:20 起，4090-48-1 GPU1 / GPU7）
- 代码：de12c09（worktree `/data/miku/work/InstinctMJ-ladonly`）；数据：`exp_v16_ladder_only`（v16 的 28 段梯子）；从头训，4096 env；启动脚本 `start_ladonly.sh <acp|ppo>`。
- 验证什么：只练梯子时，ACP（世界模型）和 PPO（无模型）谁能学会爬梯，判断梯子 0% 是 ACP 的问题还是任务本身的问题。
- 结果（12-03 20:53 `ladonly_ppo` 已停，`ladonly_acp` 仍在跑；每小时评测一轮，eval_tracker robust）：第 1–4 轮两边 success 都是 0；
  ACP 的 survive 从 0 升到 0.03（第 3 轮）、0.20（第 4 轮），PPO 一直 0。
- 结论 / 后续：`ladonly_ppo` 训了约 6.5 小时 / 3 亿步，结论已经清楚（挂得住但不往上爬），用户决定停掉腾出 GPU 7 给 `rp1AcpTrackV1_cdist_cdist`
  （见上面一节）；`ladonly_acp` 不受影响，继续跑，兼作 `cdist` 的对照（4096 env、同数据集，差异见上面一节）。
- 产物：`4090-48-1:/data/miku/runs/diag_ladder/ladonly_r<k>_<acp|ppo>/`。

#### v16_unify Stage 3 m10000 评测（12-03，4090-15）
- 代码：6130c3d；和训练一样的开关。
- 验证什么：统一失败判定后三阶段训练的整体效果。
- 结果：eval_goal 总成功率 paper 0.567 / robust 0.502。≥ 80%：walkup_platform、box_descent、uneven_climb、box_ascent（L7 前）、vault；四种楼梯 45–60%（多是 15 s 超时，走得慢约 0.5 m/s、双臂前伸）；beam / pallets / discrete_platforms 低等级好、L4 以上 0–30%；double_stones 14% / 5%；梯子全 0（靠在梯子上不爬）。eval_tracker robust 总 0.533：梯子 0/224、楼梯 0.60、stepping 0.53、walk 0.61。
- 结论 / 后续：走得慢 → 953fc25（速度线性奖励）；双臂前伸/后伸 → 6c9374f（arm_posture）。
- 产物：`4090-15:/data/miku/runs/eval_v16s3/`；本地 `logs/eval/v16unify_s3_m10000/`（goal_grid 48 段视频）。

#### ladfix_ctrl / ladfix_nlr（12-03，4090-15 GPU0 / GPU1）
- 代码：348d9b5（worktree `InstinctMJ-nlr`）；v16 m22000 → 27000，梯子 ×8 的数据（exp_v16_ladx8）+ near 抓握；2048 env（24 GB 卡，不能和其他 ladfix 直接比）；nlr 加 `ACP_NO_LEG_RUNG=1`。
- 验证什么：膝盖碰中间横杆是不是爬不上去的原因。
- 结果：climb ratio ctrl 0.12 / nlr 0.07，脚都只抬约 0.25 m，nlr 从中段掉得更多（0.55 m）。
- 结论：膝盖-横杆间隙**不是**瓶颈，问题在学习侧（策略/世界模型）。

#### ladfix：label / near / near2fix / near400（12-03 凌晨起，5090D-4 GPU0、5090D-3 GPU6、5090D-4 GPU2、5090D-2 GPU0）
- 代码：099b36c（worktree `InstinctMJ-ladfix`），near2fix 用 0b08a93（`InstinctMJ-ladfix2`）；从 v16 m22000 续训到 27000 / 32000；数据 `exp_v16_ladx8`（梯子权重 ×8，占 59.5%）。near400 = near + `ACP_GRASP_FORCE=400`。
- 验证什么：抓握规则（只能抓标注杆 vs 抓最近的杆）和加大梯子采样能不能让策略爬梯。
- 结果：全部 0/224 成功。climb ratio 中位：label m27k 0.04 / m32k 0.09；near 0.13 / 0.17；near2fix m32k 0.16；near400 m27k 0.06。near 系列从中段滑落 0.12–0.17 m（label 0.32–0.55 m），双手同时抓住 0.3 vs 0.1。脚都卡在第 2 根横档（约 0.37 m）：参考每步跨两根，机器人髋屈只到 -19°（参考 -81°）。
- 结论 / 后续：只加梯子采样就开始抬脚；near 明显更好 → 4cfa351 设为默认。下一步候选：每步只上一根、放宽梯子高度终止、梯子课程。
- 产物：`/data/miku/runs/diag_ladder/eval_<tag>`；本地 `logs/eval/ladfix_near_m27000/`、`logs/eval/ladfix_near2fix_m32000/`。

#### v16_unify Stage 3 小缓冲区（12-03 中午，4090-2 / 4090-15）
- 代码：6130c3d；`--agent.planner-ref-budget-gb 2 --agent.planner-record-budget-gb 2.5`，2048 env。
- 验证什么：24 GB 的 4090 能不能跑 Stage 3。
- 结果：3 次启动全部在几分钟内 warp OOM（非 torch 部分约 9.9 GB，torch 峰值约 14 GB）。用户 12:30 决定放弃 4090 这一路。

#### rp1_acp_v16_unify_s1（12-02 20:55 起，5090D-3 GPU2；Stage 3 在 5090D-2 GPU7）
- 代码：6130c3d（worktree `/data/miku/work/InstinctMJ-v16unify`）；数据 v16；开关 CONTACT_TARGET / PLANNED_CONTACT = surface、GRASP=1、EVAL_TERMS=1、EVAL_Z=1（clip_end_z_far 0.25 m）；30000 / 10000 / 10000。
- 验证什么：统一失败判定 + 高度终止后的完整三阶段训练。
- 过程：Stage 3 在 5090D-3 启动时被别人趁空档占卡 OOM；4090-9 上也 OOM（24 GB 不够）；12-03 11:21 在 5090D-2 GPU7 续上，14:59 三阶段完成。
- 结果：Stage 3 末尾地形等级 5.33、goal 想象存活 0.99、梯子 term 0.80。Stage 1 m9000 梯子 0/224，任何位置都不抬脚（训练统计里约 10% 的"成功"来自随机起点）。评测见上面"v16_unify Stage 3 m10000 评测"。
- 产物：`5090D-2:/data/miku/runs/instinctmj/instinct_rl/rp1AcpStage3V1_rp1_acp_v16_unify_s1/2026-12-03_03-21-55_.../model_10000.pt`；本地 `logs/eval/v16unify_ladder_m9000/`、`logs/tb/5090D-3/v16_unify_s1_stage1/`。

#### diag_wm_grasp on v15 m9721（12-02 晚，4090-9 GPU2）
- 代码：ab9a2d4；2048 env × 300 步，26 万个 8 步窗口。
- 验证什么：抓握状态不在世界模型输入里，是不是梯子上世界模型误差大的原因。
- 结果：梯子窗口误差高 5–7 倍，但抓握力只解释单步残差约 1.5%。结论：不是主因，不优先把抓握加进世界模型。

#### rp1_acp_v15_zterm_s1（12-02 19:25 起，5090D-3 GPU1）
- 代码：1cc2c2d（worktree `InstinctMJ-v15zterm`）；数据 v15；开关同 v16，但 clip_end_z_far 是 0.5 m；30000 / 10000 / 10000。
- 验证什么：加高度终止后，能不能学会往上走（楼梯/箱子/梯子）。
- 结果：先在 5090D-4 GPU0 启动，9 秒后别人占卡导致 OOM，换到 5090D-3；21:01 停在 model_9721，被 v16_unify 取代（失败判定统一后的版本）。m9721 用于 diag_wm_grasp。
- 产物：本地 `logs/tb/5090D-3/v15_zterm_s1_stage1/`。

#### rp1_acp_v14_surf_eval_s1 和对照 v14_surf_s1（12-02 13:14 起，5090D-4 GPU0）
- 代码：Stage 1 用 34e30ae 启动，第 3310 次迭代时 worktree 切到 1ec18ae，再切到 dc96482（Stage 2/3 用它）；数据 v14；开关 surface / surface / GRASP=1 / EVAL_TERMS=1；30000 / 10000 / 10000。对照 v14_surf_s1 没开 EVAL_TERMS（跟踪终止）。
- 验证什么：用"和评测一致的失败标准"训练三阶段。
- 结果：对照到 11000 停，梯子 7%、梅花桩 22% 不失败，失败主要是骨盆高度差 > 0.25 m。eval 版 Stage 1 末尾训练统计：LAFAN 94%、box50 93%、AMASS 楼梯 84%、parkour 73%、stairs_v1 72%、平衡木 52%、梯子 35%、梅花桩 29%。但 m12000 评测梯子 0%（从没踩上第一根横档）；m30000 回放所有要抬高骨盆 > 0.3 m 的片段 0/32，训练统计的高成功率是"停在底下、不查高度"的假成功。
- 结论 / 后续：加高度终止（41d4d57、1e21479）；12-02 被停在 Stage 2 model_2000，改跑 v15_zterm。
- 产物：`5090D-4:/data/miku/runs/instinctmj/pipelines/rp1_acp_v14_surf_eval_s1/`；本地 `logs/eval/v14surf_eval_ladder_m12000/`、`logs/eval/v14surf_eval_s1_m30000/`。

#### rp1_ctt_{link,point,surface}_v11_s1（12-01 起，5090D-3 GPU1 / GPU5 / GPU6）
- 代码：575cc38（worktree `InstinctMJ-ctt`）；数据 v11；`ACP_GRASP=1`、`ACP_CONTACT_TARGET=<模式>`；30000 / 10000 / 10000。和 junhan 的评测共卡（用户同意）。
- 验证什么：track_contact_target 的三种目标形式哪个好。
- 结果：Stage 1 eval_tracker（615 段 × 8）robust：surface 0.688 > link 0.659 > point 0.636（paper 0.818 / 0.784 / 0.775），surface 赢在梯子和 parkour。Stage 3 eval_goal（paper）：link 53.0%、point 45.9%、surface 40.6%（surface m6000 53.2%），和 Stage 1 的排序相反；梯子都约 0（link 是用右臂撑平台扑上去的，不是爬梯）；只有 link 学会了 getup（82%）。Stage 3 跟踪比 Stage 1 差（parkour 走完 26/28/34 → 5/9/10）。surface S3 m10000 往左偏约 20°，来自跟踪器，根因是 move2goal 不约束方向。
- 结论 / 后续：surface 设为默认（d377327）；Stage 3 梯子平台加高（d129f51）、goal env 可抓杆（29aa975）、目标朝前（67beaf0）。
- 产物：报告本地 `logs/eval/ctt_ablation/REPORT.md`；视频 `logs/eval/ctt_goal/`、`ctt_goal_ladder/`、`ctt_s3/`、`ctt_s3_free/`、`ctt_stage1_replays/`、`ctt_ladder9/`、`ctt_planner_stats/`、`ctt_goal_test/`。

#### rp1_acp_v8_grasp_s1（11-30 起，机器不明，GPU1）
- 代码：不明。run 目录名是 `2026-11-30_08-49-47`，如果是 UTC 就是北京 16:49，紧跟 fd8d135（手指抓握的最后一个崩溃修复），推断用的是 fd8d135；数据 v8；`ACP_GRASP=finger`。
- 验证什么：DH116S 手指抓握能不能让策略爬梯。
- 结果：Stage 1 m25000 梯子片段几乎全部失败（本地评测视频只有 2 段 OK）。Stage 3 启动时崩溃：别的会话把 MOTION_FOLDER 改成了本机没有的 v10，pipeline 后面的阶段重新导入了最新代码。
- 结论：长 pipeline 一律用固定提交的 worktree + 显式 `ACP_DATASET`。e38f7da 写了"手接触为什么学不会"的分析。
- 产物：本地 `logs/instinct_rl/rp1AcpTrackV1_rp1_acp_v8_grasp_s1/`、`logs/eval/v8_grasp_s1_m25000_*`、`logs/eval/v8_grasp_s1_m6000/`。

#### acp_holdout_s1、v3w_s1 / v3w_s2（11-28 起，5090D-4）
- 代码：b41f9ee（worktree `InstinctMJ-holdout`，另带一个别的会话未提交的 return_clip_weights 改动）；数据 `..._v3_train`（1111 段）/ `_v3_holdout`（196 段）；v3w 两个种子在完整 v3 上训练；30000 / 10000 / 10000。
- 验证什么：策略是在记轨迹，还是能泛化到没见过的片段。
- 结果：三组 Stage 1 跑满，Stage 2 都在第 1001 次迭代 OOM（→ 428efb1 修复）。Stage 1 robust：训练集 0.342、留出集 0.301；见过这些片段的 v3w 两个种子在留出集上 0.349 / 0.323。"没见过"的影响约 -0.03，和种子之间的差别差不多。
- 结论：不是在记轨迹，是本身欠拟合。失败回放还发现了开头跳帧（→ 跳帧修复）、爬梯一只手悬空（RP1 没开镜像增强）、LAFAN 被世界系 foot_pos_too_far 误终止（→ a57603f）。
- 产物：`5090D-4:/data/miku/runs/instinctmj/eval/stage1_holdout/`。
