# 项目记录

每次改动、每次训练/评测之后，在对应表格**最上面**加一行，一句话说清楚，细节看代码和 commit。
日期是北京时间（2026 年）；commit 写短哈希，还没提交就写"未提交"，提交后补上。

## 改动

| 日期 | commit | 改了什么 | 为什么 |
|---|---|---|---|
| 12-03 | 见本行所在提交 | 目录整理：`datasets/` 加进 .gitignore，放数据集修补后的预览视频；`logs/` 放 checkpoint 和训练/评测渲染；本地 `videos/` 拆到这两处；新增本文档 | 数据和代码分开，改动和实验有地方查 |
| 12-03 | 901bdf9, 1dce43f | 训练集 v20 = v19 + yzq 的 climb 174 段 + vault 40 段；partymimic_to_acp 读 terrain.json | 补双手撑上箱、撑越的动作 |
| 12-03 | 6c9374f | Stage 3 arm_posture，空闲手臂保持默认姿态（ACP_ARM_POSTURE） | v16 S3 双臂前伸 |
| 12-03 | 953fc25 | move2goal 改成速度线性奖励 clip(v/min(1, v_max)) | 原来 v>0.1 就满分，平地小碎步、楼梯超时 |
| 12-03 | bb773b8, 4c8dda6 | render_goal.py，按地形类型和等级渲染 Stage 3 视频 | 看 S3 每种地形在哪一级失败 |
| 12-03 | de12c09 | PPO 基线任务 Instinct-ACP-Track-RP1-PPO-v1、subset_dataset | 只练梯子时比较 ACP 和 PPO |
| 12-03 | 0ca91b0 | 训练集 v19 = v18 + 41 段撑越（vault_yzq_full_v1） | 加撑越 |
| 12-03 | efd9202, 82988b3, 907eac2 | 训练集 v18：梅花桩坑深 0.15 m，石头前后加长 | 梅花桩成功率最低，多是掉坑 |
| 12-03 | 4cfa351 | 抓握默认抓最近的杆（near），ACP_GRASP_BAR=label 关回 | ladfix 对比里 near 爬得更高 |
| 12-03 | 348d9b5 | ACP_NO_LEG_RUNG 诊断开关（横杆穿过大腿/小腿） | 验证膝盖碰横杆是不是爬不上的原因 |
| 12-02 | 099b36c, 0b08a93 | 抓握 bar_select near；参考标签换杆就松手 | 只能抓标注的杆，双手几乎抓不住 |
| 12-02 | 8975321, ab9a2d4 | replay_episodes --ref-pd；diag_wm_grasp | 梯子诊断工具 |
| 12-02 | 6130c3d | failure.py：env、想象、eval_tracker 共用一套失败判定 | 三处判定不一致 |
| 12-02 | 63957be | 训练集 v16 = v15，stairs_v1 权重减半 | stairs_v1 踏面比脚短，不改地形只降权重 |
| 12-02 | 41d4d57, 1e21479, e6c0d1a | 高度终止（骨盆高度差 > 1 m，片段末帧 ≥ 0.25 m）；eval_tracker 报高度误差 | v14 停在楼梯/箱子/梯子底下也被算成功 |
| 12-02 | 1cc2c2d, e1fcbef | Stage 1、2 回合上限 26 s | 和长片段对齐 |
| 12-02 | dc96482, affd3ae, 1851809 | Stage 3：梯子每级只差横档数、去掉 getup 地形、梯子范围对齐 ladder_v5 | 和训练数据一致 |
| 12-02 | bf6009e | 训练集 v15 = v14 去掉 5 段跪地/深蹲 LAFAN | 剔除不需要的动作 |
| 12-02 | d377327, 1ec18ae | ACP_EVAL_TERMS、两个 surface 默认开；修 Stage 3 冻结目标不推进 | 用户要求的改动默认生效 |
| 12-02 | 34e30ae, 9826c20, 0bf7a10, 5428d1f | 梯子 v10 定稿（ladder_v5），训练集 v14；Stage 3 梯子同 v10 | 新梯子数据：楼梯式上梯和跨上平台 |
| 12-01 | 575cc38, bea947e, 4a3aad7 | track_contact_target（link/point/surface）、track_planned_contact surface | 接触部位对准参考接触 |
| 12-01 | 6fee87f, 67beaf0, 29aa975, d129f51 | Stage 3：已学地形回放、目标朝前、梯子腕部吸附、梯子平台加高 | Stage 3 课程和梯子 |
| 12-01 | d929c14, 1bdb12e | ACP_EVAL_TERMS（Stage 1 失败 = eval_tracker robust 的失败） | 训练和评测的失败口径一致 |
| 12-01 | 2d71615..0ccf3b0, 9bcf747, 32d007f, e32fef8 | 梅花桩石头放大（v13）；BONES-SEED / Mixamo 梯子、yzq parkour 转 ACP | 补数据 |
| 11-30 | 0a6d1b9..7ecc1ea, ea34211 | 训练集 v8 → v10 → v11；真实平衡木动捕；梅花桩原始重定向 | 换更干净的数据 |
| 11-30 | a57603f | foot_pos_too_far 改到骨盆 yaw 系（只 RP1） | 世界系误差混进全局漂移，LAFAN 大量误终止 |
| 11-29 ~ 11-30 | 98aaa58, 63094ea 等 | FingerGrasp（DH116S 手指抓握）；Mixamo 梯子 FBX 重定向；梯子 v6–v8 | 爬梯 |
| 11-29 | 26b2719..1634502, 407e23f, 867e23f, 61f8f25 | 失败回放工具；各来源跳帧修复（v5–v7） | 回放发现开局/中途跳帧把机器人踢飞 |
| 11-29 | 428efb1 | Stage 2 planner replay 显存上限 | Stage 2 在 1001 iter OOM |
| 11-29 | f283b21, 94ebe5b | 梯子手部外力抓握（ACP_GRASP=1 开） | 爬梯要手承重 |
| 11-28 | 2c50320..1ef9f90 | 逐个加数据：parkour、box50、stairs、stepstones、getup、LAFAN、ladder、beam、amass_stairs | 扩充地形 |
| 11-28 | a2c7a06, 98b8d48, 65664e1 | train_pipeline.sh 串三阶段、SIGTERM 存 checkpoint；split_holdout；eval_goal | 长训练可迁移；泛化评测 |
| 11-15 ~ 11-27 | f2ed191..5dbd3e4, 88402a8 | RP1 24-DoF 适配，Stage 1/2/3；高度图软边梯度 | 换 RP1 机器人 |
| 11-05 ~ 11-12 | 8e88009..6a483e6 | ACP 复现（MDP、planner、SuperMimic runner） | 主线方法 |
| 10-23 ~ 10-30 | f91daa6..03563ee | SuperMimic 世界模型训练器、视觉 latent/render 两种方法 | 起点 |

## 训练 / 评测

| 日期 | commit | run（机器 GPU） | 验证什么 | 结果 |
|---|---|---|---|---|
| 12-03 | de12c09 | ladonly_acp / ladonly_ppo（4090-48-1 GPU1/7） | 只练梯子，ACP vs PPO | 进行中 |
| 12-03 | 6130c3d | 评测 v16_unify S3 m10000（4090-15） | 统一失败判定后三阶段的效果 | goal paper 0.567 / robust 0.502，tracker robust 0.533；梯子 0；楼梯多是走太慢超时 → 953fc25 |
| 12-03 | 348d9b5 | ladfix_ctrl / ladfix_nlr（4090-15 GPU0/1，v16 m22k→27k） | 膝盖碰横杆是不是瓶颈 | climb 0.12 vs 0.07，不是 |
| 12-03 | 099b36c, 0b08a93 | ladfix label / near / near2fix / near400（v16 m22k→32k，梯子 ×8） | 抓握规则 | 全部 0/224；climb 中位 label 0.09、near 0.17、near2fix 0.16 → near 设默认 |
| 12-03 | 6130c3d | v16_unify S3 smallbuf（4090-2/15） | 24 GB 卡跑 Stage 3 | 3 次 warp OOM，放弃 |
| 12-02 | 6130c3d | rp1_acp_v16_unify_s1（5090D-3 GPU2，S3 在 5090D-2 GPU7） | 统一失败判定 | 12-03 三阶段完成；m9000 梯子 0/224，任何位置都不抬脚 |
| 12-02 | ab9a2d4 | diag_wm_grasp，v15 m9721（4090-9） | 抓握是不是 WM 梯子误差的主因 | 只解释 1.5%，不是 |
| 12-02 | 1cc2c2d | rp1_acp_v15_zterm_s1（5090D-3 GPU1） | 高度终止 | 停在 9721，被 v16 取代 |
| 12-02 | 34e30ae → dc96482 | rp1_acp_v14_surf_eval_s1（5090D-4 GPU0） | EVAL_TERMS + surface 三阶段 | S1 m30000 所有上行片段 0/32（不查高度的假成功），梯子 m12000 0% → 41d4d57 |
| 12-02 | 34e30ae | rp1_acp_v14_surf_s1（5090D-4） | 对照（tracking 终止） | 停在 11000，梯子 7% |
| 12-01 | 575cc38 | rp1_ctt_{link,point,surface}_v11_s1（5090D-3 GPU1/5/6） | 三种 contact target | S1 robust surface 0.688 > link 0.659 > point 0.636；S3 goal link 53.0 / point 45.9 / surface 40.6%，梯子都 ≈ 0 |
| 11-30 | ? | rp1_acp_v8_grasp_s1（ACP_GRASP=finger） | 手指抓握 | S3 启动时崩（MOTION_FOLDER 被改成本机没有的 v10） |
| 11-28 | b41f9ee | acp_holdout_s1、v3w_s1/s2（5090D-4） | 是否在记轨迹 | m1 训练集 0.342 / 留出 0.301，差距和种子差相当 → 欠拟合；S2 OOM → 428efb1 |
