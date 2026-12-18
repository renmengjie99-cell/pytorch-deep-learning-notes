# 08 鱼书：NumPy 手写深度学习基础

> 参考：斋藤康毅《深度学习入门：基于 Python 的理论与实现》（俗称“鱼书”）。
>
> 目标：抛开 PyTorch，用 NumPy 从零实现感知机、神经网络前向传播、梯度下降、误差反向传播、优化器和卷积网络，真正理解 `loss.backward()` 和 `optimizer.step()` 在做什么。

---

## 0. 为什么要学 NumPy 版

- PyTorch 把“计算图、反向传播、优化器”都封装好了，写着很爽，但面试/排错时不知道内部发生了什么；
- 鱼书用不到 300 行 NumPy 代码实现了完整的两层网络、误差反向传播和卷积网络，是打通“公式 → 代码”的最短路径；
- 学完这一章再回头看 `nn.Conv2d`、`CrossEntropyLoss`、`Adam`，会有“原来如此”的感觉。

鱼书配套源码按章节组织，公共模块在 `common/` 下：

| 模块 | 内容 |
| :--- | :--- |
| `common/functions.py` | `step_function`、`sigmoid`、`relu`、`softmax`、`mean_squared_error`、`cross_entropy_error` |
| `common/gradient.py` | `numerical_gradient`、`numerical_gradient_no_batch` |
| `common/layers.py` | `Relu`、`Sigmoid`、`Affine`、`SoftmaxWithLoss`、`Dropout`、`BatchNormalization`、`Convolution`、`Pooling` |
| `common/multi_layer_net.py` | 任意层数全连接网络 `MultiLayerNet` |
| `common/multi_layer_net_extend.py` | 支持 BatchNorm / Dropout / 权重衰减 / Adam 等 `MultiLayerNetExtend` |
| `common/optimizer.py` | `SGD`、`Momentum`、`Nesterov`、`AdaGrad`、`RMSprop`、`Adam` |
| `common/trainer.py` | 通用训练器 `Trainer` |
| `common/util.py` | `im2col`、`col2im` 等 |

---

## 1. 感知机（Perceptron）

感知机接收多个输入，计算加权和，超过阈值输出 1，否则输出 0：

```text
y = 0  (w1·x1 + w2·x2 + b <= 0)
y = 1  (w1·x1 + w2·x2 + b > 0)
```

用 NumPy 实现各种逻辑门：

```python
import numpy as np


def AND(x1, x2):
    x = np.array([x1, x2])
    w = np.array([0.5, 0.5])
    b = -0.7
    tmp = np.sum(w * x) + b
    return 0 if tmp <= 0 else 1


def NAND(x1, x2):
    x = np.array([x1, x2])
    w = np.array([-0.5, -0.5])
    b = 0.7
    tmp = np.sum(w * x) + b
    return 0 if tmp <= 0 else 1


def OR(x1, x2):
    x = np.array([x1, x2])
    w = np.array([0.5, 0.5])
    b = -0.2
    tmp = np.sum(w * x) + b
    return 0 if tmp <= 0 else 1
```

### 1.1 异或门与多层感知机

单层感知机**无法表示异或（XOR）**——不能画一条直线把 `(0,0),(1,1)` 和 `(0,1),(1,0)` 分开。解决方法是叠两层：

```python
def XOR(x1, x2):
    s1 = NAND(x1, x2)      # 第一层：NAND、OR
    s2 = OR(x1, x2)
    y = AND(s1, s2)        # 第二层：AND
    return y


print([XOR(a, b) for a in (0, 1) for b in (0, 1)])   # [0, 1, 1, 0]
```

要点：

- 感知机是神经网络的基础；引入多层（隐藏层）就能表示非线性函数；
- 但手写权重很麻烦——接下来的神经网络用“数据自动学习权重”。

---

## 2. 神经网络的前向传播

### 2.1 激活函数

```python
def step_function(x):
    return np.array(x > 0, dtype=np.int64)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)
```

| 激活函数 | 公式 / 特点 | 备注 |
| :--- | :--- | :--- |
| 阶跃函数 | 大于 0 输出 1，否则 0 | 不连续、不可导，不适合梯度法 |
| `sigmoid` | `1 / (1 + e^{-x})`，输出 (0, 1) | 平滑、可导；深层易梯度消失 |
| `ReLU` | `max(0, x)` | 计算快，现代网络默认 |

`sigmoid` 对 NumPy 数组要能逐元素计算——利用数组广播直接写 `1 / (1 + np.exp(-x))` 即可。

### 2.2 三层网络的前向传播

以 `输入 784 → 隐藏层 1(100, sigmoid) → 隐藏层 2(50, sigmoid) → 输出 10(identity)` 为例（回归/分类 logits 输出常用恒等函数）。

符号约定：`W1` 形状 `(100, 784)`、`B1` 形状 `(100,)`，输入 `X` 形状 `(batch, 784)`。

```python
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def identity_function(x):
    return x


def init_network():
    """模拟一个已经训练好的网络权重（实际由训练得到）"""
    network = {}
    network["W1"] = np.random.randn(784, 100) * 0.1   # 注意此处按 X @ W 约定排列
    network["b1"] = np.zeros(100)
    network["W2"] = np.random.randn(100, 50) * 0.1
    network["b2"] = np.zeros(50)
    network["W3"] = np.random.randn(50, 10) * 0.1
    network["b3"] = np.zeros(10)
    return network


def forward(network, x):
    W1, W2, W3 = network["W1"], network["W2"], network["W3"]
    b1, b2, b3 = network["b1"], network["b2"], network["b3"]

    a1 = x @ W1 + b1        # 仿射变换：矩阵乘法 + 偏置
    z1 = sigmoid(a1)
    a2 = z1 @ W2 + b2
    z2 = sigmoid(a2)
    y = identity_function(z2 @ W3 + b3)   # 输出层
    return y


network = init_network()
x = np.random.randn(1, 784)
print(forward(network, x).shape)     # (1, 10)
```

> 鱼书里权重形状写成 `W1(784, 100)` 并用 `np.dot(x, W1)`，这里保持同样的 `x @ W` 约定。PyTorch 的 `nn.Linear` 把权重存成 `(out, in)`，内部做的是 `x @ W.T + b`，只是存储约定不同。

### 2.3 输出层：`softmax`

多分类输出用 softmax 把 logits 变成概率分布：

```python
def softmax(a):
    c = np.max(a)                 # 减最大值防止 exp 溢出
    exp_a = np.exp(a - c)
    sum_exp_a = np.sum(exp_a)
    return exp_a / sum_exp_a
```

逐行计算（二维输入 `(batch, classes)`）时：

```python
def softmax_2d(a):
    a = a - np.max(a, axis=1, keepdims=True)
    exp_a = np.exp(a)
    return exp_a / np.sum(exp_a, axis=1, keepdims=True)
```

### 2.4 MNIST 推理（NumPy 版）

```python
# 伪代码：读取 MNIST 测试集（自行准备 mnist.py 或 torchvision 转 NumPy）
# x_test: (10000, 784) float，像素除以 255；t_test: (10000,) 标签
# 取前 100 张做 batch 推理
x = x_test[:100]
y = forward(network, x)          # (100, 10)
pred = np.argmax(y, axis=1)
acc = np.sum(pred == t_test[:100]) / 100
print(acc)
```

---

## 3. 神经网络的训练

### 3.1 损失函数

```python
def mean_squared_error(y, t):
    return 0.5 * np.sum((y - t) ** 2)


def cross_entropy_error(y, t):
    # y: 模型输出概率；t: one-hot 或类别索引
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    if t.size == y.size:            # one-hot 标签
        t = t.argmax(axis=1)        # 转成类别索引

    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size
```

- 均方误差适合回归；
- 交叉熵是分类任务的标准损失；`+ 1e-7` 防止 `log(0)`；
- 用“类别索引”而不是 one-hot 表示标签，可以少占内存。

### 3.2 数值微分与梯度

导数定义用中心差分近似：

```python
def numerical_diff(f, x):
    h = 1e-4
    return (f(x + h) - f(x - h)) / (2 * h)


def numerical_gradient(f, x):
    h = 1e-4
    grad = np.zeros_like(x)

    for idx in range(x.size):
        tmp_val = x[idx]
        x[idx] = tmp_val + h
        fxh1 = f(x)
        x[idx] = tmp_val - h
        fxh2 = f(x)
        grad[idx] = (fxh1 - fxh2) / (2 * h)
        x[idx] = tmp_val
    return grad
```

梯度下降（学习率 `η`）：

```text
w ← w - η · ∂L/∂w
```

```python
def gradient_descent(f, init_x, lr=0.01, step_num=100):
    x = init_x
    for _ in range(step_num):
        grad = numerical_gradient(f, x)
        x = x - lr * grad
    return x
```

### 3.3 手写两层网络（数值梯度版）

结构：`Affine → Sigmoid → Affine → SoftmaxLoss`，用数值梯度更新权重：

```python
class TwoLayerNet:
    def __init__(self, input_size=784, hidden_size=100, output_size=10):
        self.params = {
            "W1": np.random.randn(input_size, hidden_size) * 0.01,
            "b1": np.zeros(hidden_size),
            "W2": np.random.randn(hidden_size, output_size) * 0.01,
            "b2": np.zeros(output_size),
        }

    def predict(self, x):
        W1, W2 = self.params["W1"], self.params["W2"]
        b1, b2 = self.params["b1"], self.params["b2"]
        a1 = x @ W1 + b1
        z1 = sigmoid(a1)
        a2 = z1 @ W2 + b2
        return softmax_2d(a2)

    def loss(self, x, t):
        y = self.predict(x)
        return cross_entropy_error(y, t)

    def numerical_gradient(self, x, t):
        def f(W):
            return self.loss(x, t)

        grads = {key: numerical_gradient(f, self.params[key]) for key in self.params}
        return grads
```

> 数值梯度 `O(参数量 × 前向计算)`，784→100→10 的网络一次梯度更新要算 7 万多次前向，只能用于教学和小样本验证；实用版本见下一节反向传播。

训练循环：

```python
# 伪代码，x_train (60000,784), t_train (60000,), 标签为类别索引
network = TwoLayerNet(input_size=784, hidden_size=100, output_size=10)
lr = 0.1
iters = 10000
batch_size = 100

for i in range(iters):
    batch_mask = np.random.choice(len(x_train), batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    grads = network.numerical_gradient(x_batch, t_batch)   # 慢，仅作理解
    for key in network.params:
        network.params[key] -= lr * grads[key]
```

要点：

- **mini-batch**：从训练集随机抽一小批样本算梯度，近似整体梯度，让每个 epoch 的更新次数大幅增加；
- **epoch**：完整看过一遍训练集；**iteration**：一次参数更新；
- 数值梯度很慢，实际训练用反向传播（下一节）。

---

## 4. 误差反向传播

### 4.1 计算图与链式法则

把计算过程画成图，反向传播时从输出往输入走，**把上游传来的导数 × 当前节点局部导数**，就能高效算出所有参数的梯度。

- 加法节点：对输入分别原样传回；
- 乘法节点：`z = x * y` 时，`∂z/∂x = y`（乘另一个输入）；
- `ReLU` 节点：输入 > 0 时原样传回，否则传 0；
- `Sigmoid` 节点：`∂y/∂x = y (1 - y)`；
- `Affine` 节点（`Y = X @ W + b`）：
  - `∂L/∂X = ∂L/∂Y @ W.T`
  - `∂L/∂W = X.T @ ∂L/∂Y`
  - `∂L/∂b = ∂L/∂Y` 沿 batch 维求和；
- `SoftmaxWithLoss` 节点：把 `softmax + cross entropy` 合成一个节点，反向时直接得到 `∂L/∂logits = (y - t) / batch_size`，形式非常简洁。

### 4.2 各层的实现要点

```python
class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout[self.mask] = 0
        return dout


class Sigmoid:
    def __init__(self):
        self.out = None

    def forward(self, x):
        out = sigmoid(x)
        self.out = out
        return out

    def backward(self, dout):
        return dout * (1.0 - self.out) * self.out


class Affine:
    def __init__(self, W, b):
        self.W, self.b = W, b
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        dx = dout @ self.W.T
        self.dW = self.x.T @ dout
        self.db = np.sum(dout, axis=0)
        return dx
```

`SoftmaxWithLoss` 的反向：取输出概率 `y`，按标签索引把对应位置减 1，再除以 batch 大小：

```python
class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None
        self.y = None       # softmax 输出
        self.t = None       # one-hot 标签

    def forward(self, x, t):
        self.t = t
        self.y = softmax_2d(x)
        self.loss = cross_entropy_error(self.y, self.t)
        return self.loss

    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        if self.t.size == self.y.size:          # one-hot
            dx = (self.y - self.t) / batch_size
        else:                                    # 类别索引
            dx = self.y.copy()
            dx[np.arange(batch_size), self.t] -= 1
            dx = dx / batch_size
        return dx * dout
```

### 4.3 用反向传播组装两层网络

一个隐藏层的完整网络：`Affine → ReLU → Affine → SoftmaxWithLoss`。

```python
class TwoLayerNetBackprop:
    def __init__(self, input_size=784, hidden_size=100, output_size=10):
        self.params = {
            "W1": np.random.randn(input_size, hidden_size) * 0.01,
            "b1": np.zeros(hidden_size),
            "W2": np.random.randn(hidden_size, output_size) * 0.01,
            "b2": np.zeros(output_size),
        }
        self.layers = [
            Affine(self.params["W1"], self.params["b1"]),
            Relu(),
            Affine(self.params["W2"], self.params["b2"]),
        ]
        self.last_layer = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def gradient(self, x, t):
        # 1. forward
        self.loss(x, t)

        # 2. backward
        dout = 1
        dout = self.last_layer.backward(dout)
        for layer in reversed(self.layers):
            dout = layer.backward(dout)

        grads = {
            "W1": self.layers[0].dW,
            "b1": self.layers[0].db,
            "W2": self.layers[2].dW,
            "b2": self.layers[2].db,
        }
        return grads
```

### 4.4 梯度校验（gradient check）

反向传播实现容易写错，用数值梯度做对照校验：

```python
def numerical_gradient(f, x):
    # 同前，略
    ...


def gradient_check(net, x, t):
    grads_num = {k: numerical_gradient(lambda W: net.loss(x, t), net.params[k])
                 for k in net.params}
    grads_bp = net.gradient(x, t)
    for key in net.params:
        diff = np.max(np.abs(grads_num[key] - grads_bp[key]))
        print(key, "max abs diff:", diff)     # 应小于 1e-4 量级
```

反向传播与数值梯度结果一致，就说明各层 backward 推导正确；数值梯度慢，只在调试时抽几个维度校验即可。

### 4.5 反向传播后的训练效果

鱼书里的实验（MNIST，两层网络，隐藏层 100）：

- 数值梯度版：训练很慢；
- 反向传播版：几千到一万步 mini-batch 后测试准确率能到 **94%–95% 左右**，速度提升几个数量级。

---

## 5. 训练技巧：优化器、权重初始化、正则化

### 5.1 优化器对比

```python
class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, params, grads):
        for key in params:
            params[key] -= self.lr * grads[key]


class Momentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = None

    def update(self, params, grads):
        if self.v is None:
            self.v = {key: np.zeros_like(val) for key, val in params.items()}
        for key in params:
            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            params[key] += self.v[key]


class AdaGrad:
    def __init__(self, lr=0.01):
        self.lr = lr
        self.h = None

    def update(self, params, grads):
        if self.h is None:
            self.h = {key: np.zeros_like(val) for key, val in params.items()}
        for key in params:
            self.h[key] += grads[key] ** 2
            params[key] -= self.lr * grads[key] / (np.sqrt(self.h[key]) + 1e-7)


class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999):
        self.lr, self.beta1, self.beta2 = lr, beta1, beta2
        self.m = None
        self.v = None
        self.t = 0

    def update(self, params, grads):
        if self.m is None:
            self.m = {k: np.zeros_like(v) for k, v in params.items()}
            self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t += 1
        for key in params:
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key] ** 2
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-7)
```

| 优化器 | 核心思想 | 直观特点 |
| :--- | :--- | :--- |
| `SGD` | 沿负梯度走 | 简单；在病态曲率方向来回震荡 |
| `Momentum` | 加“惯性”累积历史方向 | 沿沟壑方向加速，抑制震荡 |
| `AdaGrad` | 每个参数按历史梯度平方和缩小学习率 | 大梯度参数步子变小 |
| `Adam` | Momentum + RMSprop 结合 + 偏差修正 | 综合表现好，PyTorch 默认常用 |

> 教材里形象地比喻：SGD 像不看地形直线下坡，Momentum 像滚下山的小球，AdaGrad 会根据每个方向坡度调整步幅，Adam 结合两者。实际排序会随任务而变，没有绝对最优。

### 5.2 权重的初始化

- **Xavier 初始化**：适合 `sigmoid` / `tanh` 激活，让各层激活值尺度大体一致。Python 常见写法：`W = randn * sqrt(2 / (fan_in + fan_out))`；
- **He 初始化**：适合 `ReLU`，`W = randn * sqrt(2 / fan_in)`；
- 如果权重全为 0，同一层神经元完全对称、梯度相同，永远学不到不同特征——必须随机初始化。

鱼书通过画各层激活值的分布直方图发现：`sigmoid` 用标准差 0.01 的初始化会让激活值逐层集中在 0 附近（梯度消失），用 Xavier 后各层分布更均匀；`ReLU` 用 He 初始化最稳。

### 5.3 BatchNorm

对每个 mini-batch 的同一通道特征做标准化，再乘以可学习的缩放 `γ`、加上偏移 `β`：

```text
μ = mean(x), σ² = var(x)
x_hat = (x - μ) / sqrt(σ² + ε)
y = γ · x_hat + β
```

作用：

- 让各层输入分布稳定，允许更大学习率、加速收敛；
- 自带轻微正则化效果，降低对初始化的敏感度；
- 注意：训练时用当前 batch 统计量，**推理时要用训练阶段累积的 running_mean / running_var**（PyTorch 的 `model.eval()` 就是切换这个行为）。

### 5.4 过拟合与正则化

| 方法 | 原理 | PyTorch 对应 |
| :--- | :--- | :--- |
| 权重衰减（L2） | 在 loss 中加 `λ/2 · ‖W‖²`，抑制大权重 | `optimizer = Adam(model.parameters(), weight_decay=1e-4)` |
| Dropout | 训练时随机丢弃一部分神经元，推理时不丢 | `nn.Dropout(p=0.5)` |
| 早停（Early Stopping） | 验证集指标连续几轮不升就停 | 自己记录 `best_acc` / `patience` |
| 数据增强 | 扩充训练分布多样性 | `transforms` 随机翻转/裁剪/颜色抖动 |
| 集成学习 | 多个模型预测平均 | 训练多个初始化模型并平均输出 |

Dropout 中的“屏蔽”必须**只作用于训练阶段**，而且反向传播时对应梯度也要置 0；PyTorch 里 `model.train()` / `model.eval()` 已自动处理。

### 5.5 超参数搜索

- 学习率、batch size、隐藏层大小、权重衰减系数等属于超参数；
- 手工调参靠经验；更系统的做法是**随机搜索**：给每个超参数一个范围，随机采样组合，每组只训练较少 epoch 看验证集准确率；
- 鱼书实验建议：先粗搜对数尺度范围（如 lr 在 `1e-4 ~ 1e-1` 均匀取对数），再缩小范围细搜。

---

## 6. 卷积神经网络（CNN）

### 6.1 卷积与池化

- **卷积层**：用可学习的卷积核在图像上滑动，做加权求和，输出特征图；具备**局部连接**和**权值共享**，参数量远小于全连接；
- **填充（padding）**：在输入四周补 0，控制输出尺寸；
- **步幅（stride）**：每次滑动的间隔；
- **池化**：Max / Average，在窗口内取最大/平均，无参数，提供平移不变性并降采样。

输出尺寸公式（与 PyTorch 一致）：

```text
OH = floor((H + 2P - FH) / S) + 1
OW = floor((W + 2P - FW) / S) + 1
```

计算示例：输入 `(10, 1, 28, 28)`，20 个 `5×5` 卷积核、padding=0、stride=1：

```text
输出尺寸 = (28 - 5) / 1 + 1 = 24  →  (10, 20, 24, 24)
```

卷积层参数量：`out_channels × in_channels × FH × FW + out_channels`（含偏置）。

### 6.2 `im2col`：让卷积变成矩阵乘法

朴素卷积用多层循环写很慢。`im2col` 的思路是把输入中每个卷积核覆盖的小块展开成一行，拼成一个大矩阵，然后用一次矩阵乘法（`@`）计算全部输出位置：

```text
输入 (N, C, H, W)
  → im2col 展开为 (N*OH*OW, C*FH*FW)
卷积核 (FN, C, FH, FW) → 展平为 (C*FH*FW, FN)
两者矩阵乘 → (N*OH*OW, FN) → reshape 成 (N, FN, OH, OW)
反向传播时用 col2im 把梯度还原回输入形状
```

### 6.3 SimpleConvNet 结构

一个经典的“Conv → ReLU → Pool → Affine → ReLU → Affine → Softmax”小网络（MNIST 输入 `1×28×28`）：

```text
输入 (N, 1, 28, 28)
  Conv(1→30, 5×5, pad=0)   → (N, 30, 24, 24), 参数 30×1×5×5+30 = 780
  ReLU
  MaxPool(2×2, stride=2)   → (N, 30, 12, 12)
  Affine(30×12×12 → 100)   → (N, 100), 参数 43200+100
  ReLU
  Affine(100 → 10)         → (N, 10), 参数 1000+10
  SoftmaxWithLoss（训练时）
```

简单卷积网络在 MNIST 上训练几个 epoch 就能达到 **98%–99%** 的测试准确率，明显高于全连接两层网络（约 94%–95%），而且参数量还更少。

### 6.4 卷积层的反向传播与可视化

- `Convolution` 层内部就是 `im2col` + 矩阵乘：反向传播需要 `col2im` 和卷积核的转置矩阵乘；
- `Pooling` 层反向传播：梯度只回传给前向时取到最大值的那个位置，其余位置为 0；
- 可视化第一层学到的 `5×5` 卷积核：可以看到边缘、黑白块等类似 Gabor 滤波器的基元；随着层数加深，特征从边缘 → 纹理 → 物体部件逐层抽象。

---

## 7. 走向深度学习

### 7.1 经典网络结构

| 网络 | 关键贡献 |
| :--- | :--- |
| LeNet | 最早的 CNN 之一，Conv + Pool + FC 结构 |
| AlexNet | 使用 ReLU、Dropout、数据增强、GPU 训练，把深度 CNN 推向主流 |
| VGG | 重复使用 3×3 小卷积堆叠（`3×3×3` 等效感受野 7×7 但参数更少、非线性更多） |
| GoogLeNet | Inception 多分支模块；1×1 卷积降维减少计算量 |
| ResNet | 残差连接 `y = F(x) + x`，让梯度和信息可以跨层直连，从而训练上百层网络 |

### 7.2 ResNet 残差块

```text
         x
         ├─── identity shortcut ───┐
         ↓                          │
  Conv → BN → ReLU → Conv → BN → (+) → ReLU
```

- 深层网络的退化问题（层数越多训练误差反而越高）不是单纯过拟合，而是难优化；
- 残差块让网络学习残差 `F(x) = H(x) - x`，恒等映射更容易优化，梯度也能通过 shortcut 直接回传。

### 7.3 让深层网络训得动、泛化好

| 技巧 | 作用 |
| :--- | :--- |
| 使用 ReLU / LeakyReLU | 缓解 sigmoid/tanh 的梯度消失 |
| 合理的权重初始化（He / Xavier） | 保持各层激活和梯度尺度 |
| BatchNorm | 稳定分布、加速收敛、允许更大学习率 |
| 数据增强（翻转、裁剪、颜色抖动、Mixup/CutMix 等） | 扩充数据分布，减少过拟合 |
| 正则化（weight decay、Dropout） | 抑制过拟合 |
| 学习率衰减（StepLR / CosineAnnealing） | 后期精细收敛 |
| 早停 / 最优模型保存 | 防止过拟合后变差 |
| 集成（ensemble） | 多个模型平均提升稳定性和精度 |
| GPU / 混合精度（fp16） | 大幅加速训练 |
| 迁移学习 | 小数据直接复用预训练特征 |

鱼书最后实现了一个 `DeepConvNet`（多层 Conv+BN+Dropout 的深层 CNN），在 MNIST 上训练准确率接近 100%，但测试与训练差距、过拟合现象也提醒我们：**容量越大，越需要正则化和数据**。

---

## 8. 从鱼书到 PyTorch 的对照表

| 鱼书 NumPy 实现 | PyTorch 对应 | 说明 |
| :--- | :--- | :--- |
| `Affine.forward/backward` | `nn.Linear` | `x @ W.T + b`，PyTorch 自动反向传播 |
| `Relu` / `Sigmoid` | `nn.ReLU` / `nn.Sigmoid` | 激活函数 |
| `SoftmaxWithLoss` | `nn.CrossEntropyLoss` | 合并 softmax + 交叉熵，数值更稳定 |
| `Convolution`（im2col） | `nn.Conv2d` | 底层用高效卷积实现 |
| `Pooling` | `nn.MaxPool2d` | 池化 |
| `optimizer.SGD/Adam` | `torch.optim.SGD/Adam` | 同样的更新公式 |
| `Trainer` 手动循环 | 手写 epoch/batch 循环 | PyTorch 训练循环结构不变 |
| `MultiLayerNet.gradient()` | `loss.backward()` | PyTorch 自动构建计算图 |
| `Dropout` / `BatchNormalization` 层 | `nn.Dropout` / `nn.BatchNorm2d` | `model.train()` / `eval()` 切换模式 |
| 权重 dict + 手动更新 | `nn.Parameter` + `optimizer.step()` | 参数自动注册、自动求导 |

> 学完这一章再回看第 4–7 章：`optimizer.zero_grad()` 对应清空 `grads`；`loss.backward()` 对应从 `SoftmaxWithLoss` 开始逐层 `backward`；`optimizer.step()` 对应 `params[key] -= lr * grads[key]`。

---

## 自测题

1. 为什么单层感知机不能表示异或？多层感知机如何解决？
2. `sigmoid`、`ReLU` 各自的优缺点是什么？为什么深层网络更常用 ReLU？
3. `softmax` 中为什么要减去输入的最大值？
4. 交叉熵损失为什么通常和 `softmax` 配套使用？`SoftmaxWithLoss` 反向传播为什么是 `y - t` 的形式？
5. 数值微分为什么用中心差分而不是前向差分？它和反向传播各自适合什么场景？
6. `Affine` 层 `Y = XW + b` 的三个梯度公式是什么？
7. Momentum、AdaGrad、Adam 分别解决了 SGD 的什么问题？
8. Xavier 和 He 初始化分别适合什么激活函数？公式里的 `fan_in`、`fan_out` 是什么？
9. BatchNorm 在训练和推理阶段的统计量有什么不同？
10. 写一个 `Conv2d(3, 8, 3, padding=1, stride=1)`，输入 `(4, 3, 32, 32)`，输出形状和参数量是多少？
11. 残差连接为什么能缓解深层网络训练困难？
12. `Dropout` 在训练和推理阶段的行为有什么不同？PyTorch 靠什么切换？

> 参考答案要点：1. 异或线性不可分，单层感知机只能画一条直线；堆叠 NAND/OR 隐藏层再加 AND 输出层即可；2. sigmoid 平滑可导但两端饱和、梯度消失；ReLU 正区间不饱和、计算快，负半轴稀疏；3. 防止 `exp` 数值溢出，结果不变；4. 交叉熵配合 softmax 使梯度形式简洁且数值稳定，反向为 `(y - t)/N`；5. 中心差分误差是 `O(h²)`，比前向差分 `O(h)` 更准确；数值梯度用于正确性校验，反向传播用于实际训练；6. `dx = dout @ W.T`，`dW = X.T @ dout`，`db = sum(dout, axis=0)`；7. Momentum 抑制震荡/加速沟壑方向；AdaGrad 按历史梯度自适应降低学习率；Adam 结合两者并做偏差修正；8. Xavier 适合 sigmoid/tanh，He 适合 ReLU；fan_in / fan_out 是输入/输出维度（卷积里是 `in_ch × kH × kW` 和 `out_ch × kH × kW`）；9. 训练用当前 batch 的均值方差，推理用训练累积的 running_mean/var；10. 输出 `(4, 8, 32, 32)`，参数 `8×3×3×3 + 8 = 224`；11. shortcut 让恒等映射容易学，梯度可直接回传到浅层；12. 训练时按概率随机置 0 并缩放，推理时不丢弃；PyTorch 通过 `model.train()` / `model.eval()` 切换。
