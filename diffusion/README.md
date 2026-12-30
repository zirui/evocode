# MNIST diffusion in 396 bytes

All four kernels use six reverse diffusion steps and a spline decoder. Each run compares 1,000 generated digits against 5,000 real images. Higher reward means closer class distributions, not higher classification accuracy.

| Version | Change | Dev reward | Test reward |
| --- | --- | ---: | ---: |
| [V1](v1.py) | Hand-drawn control points | 0.87123 | — |
| [V2](v2.py) | Recentered, thinner strokes | 0.93569 | — |
| [V3](v3.py) | Revised shapes, less jitter | 0.93055 | — |
| [V4](solution.py) | Restored V2's six, increased jitter | **0.94675** | **0.94613** |

Only V4 was evaluated on test. [Per-digit results](results.jsonl).

![V4 test samples, one digit per row](samples.png)

在仓库根目录运行：

```bash
uv run --locked python -m diffusion.prepare
uv run --locked python diffusion/check.py  # replay saved results and check invalid inputs
uv run --locked python eval.py diffusion diffusion/solution.py --grid /tmp/digits.png
# 方案冻结后仅做最终评测
uv run --locked python eval.py diffusion diffusion/solution.py --split test
```

默认复用 `~/data/mnist` 的官方 gzip，缺失则下载，均校验 SHA-256。输出在 `${EVOCODE_DATA:-~/data/evocode}/diffusion/`。种子 42，从官方训练集每类抽 500 张作 `dev.npy`，剩余 55,000 张保存为 `train.npz`（`images`, `labels`）；从官方测试集每类抽 500 张作 `test.npy`。两个参考集均为 `(10,500,28,28)` 的 uint8，第一维为数字。

## 给 LLM 的任务

- 只提交一个 UTF-8 Python 文件，最多 **399 字节**，含导入、常量和换行。每张图独立执行，初始变量只有数字 `c`（0–9）和 `X`（21 个独立的 N(0,8²) 样本）。实现多步反向扩散，最后将 `X` 覆写为 `[0,1]` 的实数 28×28 灰度图，黑底白字。
- 只用 NumPy/SciPy 数值运算，随机性仅来自输入。禁止神经网络、预训练模型、传统 ML 模型（含 LinearSVC、Ridge）、外部文件、联网及跨样本状态。评测器检查大小和输出，不是沙箱；算法合规需审查源码，未审查的候选应在隔离环境运行。
- 修改候选 → 运行上述 dev 命令 → 检查报错或 JSON 中的 `reward`（越大越好）、`mmd2_by_digit`（按 0–9 排列，越小越好）及网格（每行同一数字）→ 保留更优版本再迭代。不要用 test 调参。

## 评测与基线

每类生成 100 张（dev/test 噪声种子 101/202），与同类真实图各做 2×2 均值池化。令 d 为 14×14 图的平方欧氏距离，核 `k=(exp(-d/12)+exp(-d/35))/2`。每类 `MMD²=mean(k生成生成)+mean(k真实真实)-2mean(k生成真实)`，包含对角线。`score=reward=1-mean(MMD²)/2`，范围 [0,1]。这是分布相似度，不是识别率；类内重复也会影响得分。

`solution.py` 参考 curve398 的解析潜空间扩散：每类手写 9 个网格控制点，以 `36+x+9y` 编码。六步噪声方差从 64 逐次除以 4，用双峰高斯先验的解析后验均值与当前状态取平均。18 维扰动曲线，另 3 维控制倾斜、宽度和笔粗，再用三次样条采样点到像素的最短距离绘制。无需训练或加载权重。
