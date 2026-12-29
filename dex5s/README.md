# Dex5-S：从 21 个关键点到 22 个关节角

独立的在线重定向小实验。仅使用合成关键点和 MuJoCo 正向运动学，不使用摄像头、MediaPipe、学习模型或官方 IK。目标是让机器人跟踪人手几何，不是预测参考求解器的关节角。

```sh
cd dex5s
uv sync --locked
uv run --locked python -m unittest -v
uv run --locked lab.py static.py
uv run --locked lab.py curl.py
uv run --locked lab.py solution.py              # dev，每次一行 JSON
uv run --locked lab.py solution.py --split test # 冻结后才运行
```

## 给生成代码的 LLM

仅提交一个 **<500 bytes** 的 UTF-8 Python 文件（包括 import、空白和换行）。实现 `predict(p, prev)`，只用 Python 和 NumPy 写几何、数学或时序规则。禁止神经网络、预训练模型、传统 ML（包括 LinearSVC、Ridge 等）、现成 IK、外部代码/数据、访问评测器、按样本编号查表和未来帧。LLM 只在实验外生成代码，不参与推理。

- `p` 为 `(21,3)` 毫米坐标，右手掌局部系，+X 向拇指，+Y 向指尖，+Z 为弯曲方向。0 为腕，之后拇食中无小，每指从近端到指尖 4 点。`prev` 为上帧裁剪后的 22 个关节角，每段重置为零。
- 返回 `(22,)` 有限弧度，按 `hand.xml` 顺序。拇指 pitch/roll/yaw1/2/3，食中无名指各 roll1/yaw/roll2/roll3，小指额外在前面加 pitch。屈曲时食中无名指 roll1 为正，小指为负，四指 roll2/3 均为负。评测器按机械限位裁剪。
- 每轮仅修改候选文件，运行 `uv run --locked lab.py candidate.py`。结合分项误差和 `loss_by_gesture` 诊断最差动作，修改规则，记录源码、字节数和 dev reward，保留更好的版本。固定预算后冻结最高分版本，再由独立评测者跑 test。不要根据 test 调参。
- 脚本检查字节数、形状和有限值，直接执行候选，**不是沙箱**。模型禁令及数据隔离需审查源码，正式评测请隔离运行。无需 API key 或内置 LLM 服务。

## 数据和评分

`data.py` 按固定种子在线生成，独立于机器人模型。每只合成手有不同的骨长、掌形、动作幅度及测量噪声。握拳、逐指波动、张指、混合屈伸各 90 帧（30 Hz）。dev 4 只手共 1440 帧，test 另 8 只共 2880 帧。两组共享动作生成规律，种子公开，衡量同分布泛化，不代表真实人手或未见动作表现。

`lab.py` 对每帧调用 `mj_forward`，每指取第 1、3、4、5 个参考点，单位转为 mm。令误差为机器人点减目标点，以下各项取向量二范数再平均：

- T：5 个指尖误差；J：其余 15 点误差。
- O：四指相对拇指的指尖向量误差（非物理接触）。
- M：相邻帧指尖位移误差，单位 mm/帧，不跨片段。

`loss = 0.5*T + 0.2*J + 0.3*O + M`，按手和动作等权平均，`reward = 100 / (1 + loss/20)`，越高越好。耗时不计入 reward。这里不模拟碰撞、力矩或电机动态，不用于真机安全判断。

## 首轮结果

| 文件 | bytes | dev reward | test reward | test 指尖误差 mm |
|---|---:|---:|---:|---:|
| static.py（零位） | 34 | 24.6805 | 24.6978 | 63.46 |
| curl.py（指骨俯仰差） | 250 | 41.6920 | 42.4776 | 17.97 |
| solution.py（加侧摆和拇指对掌） | 358 | 65.6793 | 67.0925 | 7.38 |

根据 dev 反馈，先用拇指尖 X 位置估算对掌程度并加入侧摆（346 bytes，53.4488），再用二次项修正深屈时拇指 Z 向偏差。当前结果是一次代码迭代示例，不是 LLM 相比等预算参数搜索更强的证据。

`hand.xml` 来自 [Unitree Dex5-S Vision Teleop](https://github.com/unitreerobotics/unitree_dex5s_vision_teleop/blob/0f03004a27989426322119fad9180624e1605288/assets/robots/unitree_dex5s/dex5s_right_mujoco.xml)，保留关节、惯量与参考点，移除网格、驱动等非运动学内容，根坐标改为掌坐标。见 `LICENSE.unitree` 与 `LICENSE.unitree_ros`。
