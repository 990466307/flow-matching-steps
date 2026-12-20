# 四次网络调用时，三个自由度能保留多少收益？

本实验在 MNIST 和 Fashion-MNIST 上小规模复现 [Shaul 等人的 Bespoke Solvers for Generative Flow Models](https://arxiv.org/pdf/2310.19075)，并与受经典二阶条件约束的 RK2 方法比较。训练使用独立配对的像素空间 U-Net，每个数据集三个种子。二维 OT 和变速实验属于早期探索，不参与本次统计。

## 从原始记录核对汇报

在项目根目录执行 `python check_budgets.py`，仅需标准库。程序检查各方法、种子、预算、四次调用的历史结果以及匹配实验的学习率选择，重建 [汇总表](results/pixels/budgets/summary.csv)。主测试、复核及两次调用时的重复方案均有明细，记录数不能当作独立训练次数。

| 位置 | 读取条件 |
| --- | --- |
| 第 4 页实际预测时刻 | `results/pixels/budgets/fashion_0_4.json` 中的 both |
| 第 6 页经典基线与复现 | primary、main、nfe=4、pixel_sw2_sq，mean 乘 1000 |
| 第 7、8 页协议与样图 | matched.py 和 match_*.json，种子 0，噪声 9013 的前七列 |
| 第 9、12 页统一条件 | matched、main 或 disjoint、nfe=4、pixel_sw2_sq，gain |
| 第 10 页消融 | primary、main、nfe=4、time / stage / both，固定学习率 0.085 |
| 第 11、17 页预算 | primary、main、nfe=2/4/8、midpoint / both，mean、gain 和 gain_sd |
| 第 16 页三个指标 | matched、main、nfe=4，分别读取三个指标的 gain |

`mean` 和 `sd` 是三次训练的原始误差均值和样本标准差。`gain` 是按相同模型配对计算 100 × (1 − 方法误差 / 中点法误差) 后的平均值，`gain_sd` 是三个降幅的样本标准差。每次测试使用 1024 张真实图和 512 个固定投影方向。disjoint 使用另 933 张真实图、全新噪声与投影，同一批网络。feature_distance 使用独立分类器的 64 维特征。endpoint_per_pixel 衡量同噪声、裁剪前相对 32 步中点解的均方误差。

## 复现边界和关键结果

- [bespoke.py](bespoke.py) 实现预印本式 19–21 的尺度、时间变换和更新，式 25–26 的加权局部误差，式 28 的时间梯度，以及附录 D.3 / F 的传播系数和参数约束。时间以归一化正间隔表示，初始尺度取 1。计数扣除归一化冗余。两步的传播损失为第一步偏差乘第二步传播系数，再加第二步偏差。按论文取 Lτ=1，未验证该数对本网络构成严格上界。
- primary 中的 bespoke 使用 SciPy RK45（Dormand–Prince 5(4)）存储 129 个等距快照再线性插值，Adam 学习率 0.002。固定 64 份校准噪声，报告前 40 次损失评估中的最优参数，bespoke120 延长至 120 次。与原论文的在线抽样、图像任务、训练规模及指标不同。四次调用时，主指标相对均匀中点法分别下降 21.8% 和 29.5%。
- [pixel_solver.py](pixel_solver.py) 用 32 步中点解为目标，在 64 份相同噪声上优化终点均方误差，Adam 学习率 0.085，40 次更新。time 只调步长，stage 只调步内比例并同步更新权重，both 联合校准。调用次数为 2 时只走一步，time 与 midpoint 相同，both 与 stage 相同。4 次时 both 的降幅分别为 16.4% 与 65.6%。8 次时为 1.0% 与 9.3%。
- [matched.py](matched.py) 是追加对照。双方共用终点、噪声、优化器和学习率候选 0.002、0.015、0.085，每档 40 次，按校准误差选择。matched 中的 bespoke_end 是改变训练目标的完整结构，区别于论文复现，也区别于 primary 中只用 0.002 的 bespoke_end。主测试的完整结构与简化版分别为数字 28.5% 和 16.4%、服饰 64.7% 和 65.6%。服饰复核顺序反转为 63.6% 和 63.2%。三个种子无法证明两法等价。测试图和标签不用于优化。该对照在观察主实验后追加。
- `results/pixels/budgets` 中按数据集、种子、预算保存 CSV 和参数 JSON。matched.csv 另列统一目标的逐模型结果。match_ 开头的 JSON 记录学习率选择依据。完整结构保存 t、dt、s、ds，简化方案保存 h、c。训练轨迹与测试数据分别记录。四次调用计新图推理，校准要另付代价。

## 用附带权重复跑

原始 CSV 建议保留一份，重新运行会写入对应结果。Python 3.12、CPU、项目依赖见 requirements.txt。首次评测通过 images.py 下载两套公开测试图，校验 SHA-256。下面先生成历史中点参考解和求解器结果，再运行本次复现。预算脚本的 --resume 只在中断续跑时使用。

```sh
python -m pip install -r requirements.txt
python -m unittest discover
for seed in 0 1 2; do
  python pixel_solver.py --seed "$seed"
done
python budget.py
python matched.py
python check_budgets.py
```

附带权重的材料包保留本次六个 U-Net 和两套评价分类器。若从仓库重新训练，可先对每个种子运行 `python pixel_train.py --seed 0`（把 0 换成对应种子），并执行以下命令训练两个分类器。不同机器上训练数值可能有差别，重训后核对历史四次调用表时应使用本轮生成的主测试记录。

```sh
python -c 'import torch, pixel_metrics as m; torch.set_num_threads(2); [m.train_probe(ds) for ds in m.SOURCES]'
```
