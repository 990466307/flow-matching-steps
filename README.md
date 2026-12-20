# When Do Sampling Schedules Matter in Flow Matching?

**四次网络调用，三个自由度能保留多少收益？**

本次课程汇报聚焦 [Bespoke RK2 小规模复现与简化实验](BESPOKE.md)。固定六个像素生成模型，在相同调用预算下比较原文方法与受约束的二阶求解器。统一校准目标与学习率搜索后，服饰上两种结构的像素分布降幅接近，手写数字上完整结构的降幅更大。

[对照实验逐组统计](results/pixels/budgets/summary.csv) · [复现实现](bespoke.py) · [统一校准条件](matched.py)

## 前期实验与已有基线

复现 [Tong 等人的 OT-CFM 第 5.1 节](https://arxiv.org/abs/2302.00482) 中的部分二维实验，比较独立随机配对和最优传输配对。参考 [BOSS](https://arxiv.org/abs/2312.16414) 的动态规划思路，在冻结生成网络的条件下比较局部误差与终点误差两种选点目标。进一步在像素空间中，检验调整每步内部取样位置能否改善中点法。

## 实验流程

1. 给起点和目标样本配对，训练一个小型神经网络预测不同时刻的移动速度。
2. 每次生成限制为 2、4 或 8 次网络调用。在独立校准样本上调整时间点，然后冻结。
3. 用相同测试起点生成样本，在二维分布、MNIST 和 Fashion-MNIST 上比较目标分布误差与高精度数值解的终点偏差。

**四次调用的结果**　每个数据集独立训练三次，联合调整步长与步内位置后，相对均匀中点法，MNIST 和 Fashion-MNIST 的像素分布误差平均下降 16.4% 和 65.6%。服饰上只调步内位置也有 65.9% 的降幅。详见[三次训练与留出测试](results/pixels/replication/report.md)。

[选题摘要](proposal.md) · [二维实验](results/report.md) · [图像实验](results/images/report.md) · [固定路径、改变速度](results/clocks/report.md) · [像素模型与跨数据集迁移](results/pixels/report.md)

![三次独立训练的消融和复核](results/pixels/replication/replication.png)

## 复现

仅核对仓库中的结果可直接运行 `python verify_results.py`，无需训练、联网或安装依赖。

完整复现使用 Python 3.12 和 CPU。绘图需中文字体，例如 Hiragino Sans GB 或 Noto Sans CJK SC。二维数据由程序生成，图像实验会下载并校验两个公开数据集。运行下列脚本会重新生成本地模型及结果。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py
python evaluate.py
python plot.py
python images.py
python image_eval.py
python image_plot.py
python clocks.py
python plot_clocks.py
python pixel_train.py
python pixel_solver.py
python pixel_metrics.py
python pixel_transfer.py
python pixel_plot.py
for seed in 1 2; do
  python pixel_train.py --seed "$seed"
  python pixel_solver.py --seed "$seed"
done
python replicate.py
python pixel_timing.py
python plot_replication.py
python verify_results.py
```
