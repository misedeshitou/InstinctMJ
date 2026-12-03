# InstinctMJ 项目约定

## 目录

- `src/`：代码（唯一被 git 跟踪的主体）。
- `datasets/`（git 忽略）：从服务器拷下来的数据集修补后的预览视频，每个数据集版本一个子目录。
- `logs/`（git 忽略）：训练、评测产物。`logs/eval/<run>_<checkpoint>/` 放评测结果和渲染视频，`logs/instinct_rl/` 放 checkpoint，`logs/tb/` 放 tensorboard。
- `docs/HISTORY.md`：改动和训练/评测记录。

## 每次都要更新 docs/HISTORY.md

- 每次代码改动提交后，在「改动」表最上面加一行：日期、commit、改了什么、为什么。
- 每次启动或结束训练/评测，在「训练 / 评测」表最上面加一行或更新那一行：日期、commit、run 名和机器、验证什么、结果（进行中就写"进行中"，出结果后补）。
- 一行一句话，不写实现细节。
