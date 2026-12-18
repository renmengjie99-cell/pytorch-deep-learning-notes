# PyTorch 与深度学习基础知识学习笔记

> 一份把 **张量基础 → 数据加载 → 预处理与可视化 → 网络模块 → 训练闭环 → 模型保存与迁移学习 → 图像分类实战 → NumPy 手写深度学习** 串起来的 PyTorch 入门学习笔记。

这份笔记面向想系统学习 **PyTorch 深度学习 / 计算机视觉入门** 的读者。内容按“先会用框架、再理解原理、最后做项目”的顺序组织，每一章都配有可复制的最小代码片段、要点表、踩坑记录和自测题。

- 以 **PyTorch 实战 + CNN 图像分类** 为主线：覆盖小土堆 PyTorch 入门教程的核心知识点与课程实战；
- 用一章篇幅把《深度学习入门：基于 Python 的理论与实现》（“鱼书”）里的 NumPy 手写实现串起来，帮助理解 `loss.backward()` 背后发生了什么；
- 代码中的数据路径统一使用相对路径（如 `./data`），不包含任何本机绝对路径、密钥或私有数据；
- 数据集、训练权重（`.pth`）、TensorBoard 日志等大文件不进入仓库，按章节说明自行下载或生成。

---

## 这份笔记适合谁

- 会一点 Python，想系统入门 **PyTorch 与深度学习** 的同学；
- 正在看小土堆 PyTorch 教程、鱼书或图像识别课程，希望把零散 Notebook 整理成知识体系的人；
- 准备算法岗 / 深度学习实习面试，需要“概念 + 代码 + 项目讲法”的人；
- 想把这份笔记作为自己的 GitHub 仓库，边学边补充的人。

---

## 知识地图

```mermaid
flowchart LR
    A["01 环境与张量基础<br/>Tensor · dtype · shape · device · autograd"] --> B["02 Dataset 与 DataLoader<br/>__len__ · __getitem__ · batch · shuffle"]
    B --> C["03 transforms 与 TensorBoard<br/>ToTensor · Normalize · 数据增强 · 可视化"]
    C --> D["04 nn.Module 与网络层<br/>Linear · Conv2d · MaxPool2d · ReLU · Sequential"]
    D --> E["05 损失、优化器与训练循环<br/>CrossEntropyLoss · SGD/Adam · zero_grad · StepLR"]
    E --> F["06 模型保存与预训练模型<br/>state_dict · checkpoint · VGG16 · 迁移学习"]
    F --> G["07 图像分类实战<br/>CIFAR-10 CNN · MNIST CNN · Flowers-102 ResNet 微调"]
    A --> H["08 鱼书：NumPy 深度学习基础<br/>感知机 · 反向传播 · 优化器 · im2col · CNN"]
    E --> H
    G --> I["09 面试速查与自测"]
    H --> I
    I --> J["10 API 速查"]
```

一句话主线：

> **Dataset 负责“样本从哪来”，transforms 负责“样本长什么样”，nn.Module 负责“模型结构”，Loss + Optimizer 负责“如何学习”，TensorBoard 负责“看见训练过程”，迁移学习负责“少数据也能训好”。**

---

## 章节目录

| 章节 | 你会学到 |
| :--- | :--- |
| [01 环境与张量基础](docs/01-环境与张量基础.md) | PyTorch 安装与 CPU/GPU 检查、Tensor 创建、shape / dtype / device、常用数学与变形操作、广播、`argmax`、autograd 自动求导 |
| [02 数据加载 Dataset 与 DataLoader](docs/02-数据加载Dataset与DataLoader.md) | 自定义 `Dataset`（`__init__` / `__len__` / `__getitem__`）、蚂蚁蜜蜂数据集、`+` 拼接数据集、`DataLoader` 的 `batch_size` / `shuffle` / `drop_last` / `num_workers`、内置数据集读取 |
| [03 图像预处理与 TensorBoard](docs/03-图像预处理与TensorBoard.md) | `ToTensor`、`Normalize`、`Resize`、`Compose`、`RandomCrop`、翻转/旋转/颜色抖动/灰度、训练与验证 transform 的区别、`SummaryWriter` 的 `add_scalar` / `add_image` |
| [04 神经网络模块 nn.Module](docs/04-神经网络模块nn.Module.md) | `nn.Module` 模板、`forward`、`Sequential`、`Linear`、`Conv2d` 通道与尺寸计算、`MaxPool2d`、`ReLU` / `Sigmoid`、`Flatten`、CIFAR-10 三层 CNN 结构、`nn.functional` vs `nn.Module` |
| [05 损失函数、优化器与训练循环](docs/05-损失函数优化器与训练循环.md) | `L1Loss` / `MSELoss` / `CrossEntropyLoss`、`SGD` / `Adam`、`zero_grad → backward → step`、CIFAR-10 完整训练与测试模板、`StepLR`、`train()` / `eval()` / `no_grad()` |
| [06 模型保存、加载与预训练模型](docs/06-模型保存加载与预训练模型.md) | 保存整个模型 vs `state_dict` vs checkpoint、`map_location`、`weights_only`、VGG16 改分类头、`requires_grad` 冻结、特征提取与微调、`pretrained` 弃用替代写法 |
| [07 图像分类实战](docs/07-图像分类实战.md) | CIFAR-10 CNN 全流程、MNIST CNN（改自 LeNet）、Flowers-102 花卉分类（ImageFolder + 数据增强 + ResNet18 两阶段微调 + 单张图片推理 + 检查点续训） |
| [08 鱼书：NumPy 深度学习基础](docs/08-鱼书NumPy深度学习基础.md) | 感知机与异或门、阶跃/`sigmoid`/`ReLU`、矩阵乘法前向传播、`softmax`、交叉熵、数值微分与梯度下降、计算图与误差反向传播、`SGD`/`Momentum`/`AdaGrad`/`Adam`、`im2col` 与 `SimpleConvNet`、深层网络技巧 |
| [09 面试速查与自测](docs/09-面试速查与自测.md) | 高频概念问答、CNN 尺寸/参数量计算、过拟合与欠拟合、BatchNorm、ResNet、迁移学习、训练排错清单、项目 STAR 讲法、自测题 |
| [10 API 速查](docs/10-API速查.md) | 一页纸速查：Tensor 操作、`nn` 模块、数据加载、transforms、优化器与调度器、训练/推理模板、保存加载、TensorBoard、常见报错 |

---

## 建议学习路线

### 阶段 1：PyTorch 基础（约 1 周）

1. 读 [01 环境与张量基础](docs/01-环境与张量基础.md)，跑通安装验证与张量操作。
2. 读 [02 数据加载 Dataset 与 DataLoader](docs/02-数据加载Dataset与DataLoader.md)，自己写一个读取本地图片文件夹的 `Dataset`。
3. 读 [03 图像预处理与 TensorBoard](docs/03-图像预处理与TensorBoard.md)，用 `SummaryWriter` 画出 `y = 2x` 并把一张图写进 TensorBoard。

**检查点**：能说清 `Tensor` 的 `shape` 每一维含义（`N/C/H/W`）；能解释 `ToTensor()` 做了哪三件事；能独立写出 `Dataset` 的三个魔术方法。

### 阶段 2：搭建网络与训练（约 1 周）

1. 读 [04 神经网络模块 nn.Module](docs/04-神经网络模块nn.Module.md)，手写 CIFAR-10 三层 CNN，并用 print 逐层检查特征图尺寸。
2. 读 [05 损失函数、优化器与训练循环](docs/05-损失函数优化器与训练循环.md)，跑通 10 个 epoch 的 CIFAR-10 训练，记录 loss 与 accuracy 曲线。
3. 读 [06 模型保存、加载与预训练模型](docs/06-模型保存加载与预训练模型.md)，分别用两种方式保存 / 加载模型，并改动 VGG16 的分类头。

**检查点**：能默写训练循环五步；能说清 `optimizer.zero_grad()` 的位置与原因；能说出 `nn.Module` 和 `nn.functional` 的区别。

### 阶段 3：图像分类实战（约 1–2 周）

1. 读 [07 图像分类实战](docs/07-图像分类实战.md)，先跑 MNIST CNN（CPU 也能很快跑完），再跑 CIFAR-10，最后做 Flowers-102 迁移学习。
2. 重点练习：`ImageFolder` 标签映射、两阶段微调（冻结 → 解冻）、最优 checkpoint 保存、单张图片推理。
3. 把训练曲线、验证集准确率和踩坑记录写进自己的 README。

**检查点**：能说清为什么先冻结训练分类头、再解冻用小学习率微调；能解释为什么验证集和推理要用同一套 transform；能独立排查“loss 不降 / 验证准确率为 0”。

### 阶段 4：理解原理与面试（约 1 周）

1. 读 [08 鱼书：NumPy 深度学习基础](docs/08-鱼书NumPy深度学习基础.md)，自己用 NumPy 写一遍两层网络的前向、数值梯度和反向传播，并跑通 MNIST 小样本训练。
2. 用 [09 面试速查与自测](docs/09-面试速查与自测.md) 自测，准备 2 分钟和 5 分钟两个版本的项目介绍。
3. 写代码时把 [10 API 速查](docs/10-API速查.md) 放在旁边当字典查。

---

## 环境与约定

### 依赖安装

推荐用 conda 或 venv 建独立环境，再安装依赖：

```bash
# 建议先用 conda 创建环境
conda create -n pytorch-notes python=3.10 -y
conda activate pytorch-notes

# 按需安装 CPU 版（没有 NVIDIA 显卡时）。以 PyTorch 官方教程给出的当前命令为准：
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
# 有 CUDA 显卡时到 https://pytorch.org/get-started/locally/ 选择对应 CUDA 版本的安装命令。

pip install torch torchvision torchaudio
pip install numpy matplotlib pillow tensorboard tqdm
```

验证安装：

```python
import torch

print(torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
```

> 本笔记中的多数入门示例（MNIST / CIFAR-10 小模型）在 CPU 上也能跑；Flowers-102 的 ResNet 两阶段训练在 CPU 上较慢，有 GPU 时优先用 GPU。

### 约定

- 数据集路径统一写成相对路径（如 `./data`、`./dataset`、`./flower_data`），首次运行由 `torchvision.datasets` 自动下载或自行解压到该目录；
- 代码中的 `...` 表示省略的实现，复制后需要补全；
- 所有图片在 PyTorch 中的默认维度是 `(C, H, W)`，批量数据是 `(N, C, H, W)`，与 PIL / OpenCV 的 `(H, W, C)` 不同；
- 训练前先看数据、先做小样本冒烟测试（1–2 个 batch 能跑通），再开始长训练。

### 仓库不包含的内容

为了让仓库保持轻量、克隆即读，以下内容不提交：

- 数据集：CIFAR-10、MNIST、蚂蚁/蜜蜂、Flowers-102 等；
- 模型权重：`*.pth`、`*.pt`、`*.ckpt`；
- 运行日志：`logs/`、`runs/`、`__pycache__/`、`.ipynb_checkpoints/`。

`.gitignore` 已做好对应排除。

---

## 如何使用这份笔记

- **第一遍**：按 `01 → 10` 顺序阅读，边读边把代码块复制到 Jupyter 或脚本里运行；
- **第二遍**：按主题跳读，配合每章末尾的“自测题”查漏补缺；
- **动手**：至少完整跑通一个 CIFAR-10 CNN 和一个迁移学习项目，把曲线和结论记录下来；
- **查漏**：面试前看 [09 面试速查与自测](docs/09-面试速查与自测.md)，写代码时看 [10 API 速查](docs/10-API速查.md)。

如果发现错误或有补充，欢迎提 Issue 或 PR 一起完善。

---

## 安全与使用提醒

- 不要从不可信来源加载 `.pth` / `.pt` 权重：`torch.load` 底层使用 pickle，加载恶意文件可能执行任意代码。新版本 PyTorch 默认 `weights_only=True`，优先保存和加载 `state_dict`，并只在确信来源可信时才使用 `weights_only=False`；
- 不要把本机绝对路径、用户名、数据集私有链接写进要公开的 Notebook；发布前检查一遍 `output` 输出里是否残留路径或密钥；
- 数据集和模型权重遵守各自的开源协议 / 使用条款，不要将未授权的数据二次分发到仓库。

---

## 参考链接

- PyTorch 官方文档：<https://docs.pytorch.org/docs/stable/index.html>
- PyTorch 教程（Learn the Basics）：<https://docs.pytorch.org/tutorials/beginner/basics/intro.html>
- torchvision 文档：<https://docs.pytorch.org/vision/stable/index.html>
- TensorBoard 文档：<https://www.tensorflow.org/tensorboard/get_started>
- 小土堆 PyTorch 教程（B 站）：<https://www.bilibili.com/video/BV1hE411t7RN>
- 斋藤康毅《深度学习入门：基于 Python 的理论与实现》（“鱼书”）
- Oxford Flowers-102 数据集：<https://www.robots.ox.ac.uk/~vgg/data/flowers/102/>
- ResNet 论文 *Deep Residual Learning for Image Recognition*：<https://arxiv.org/abs/1512.03385>

> 这份笔记是个人学习整理，代码以对应版本的 PyTorch / torchvision 实际 API 为准；torchvision 的部分接口（如 `pretrained=True`）已弃用，遇到行为差异时以官方文档和实际运行为准。
