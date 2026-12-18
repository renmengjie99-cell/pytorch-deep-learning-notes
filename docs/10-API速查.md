# 10 API 速查

> 写代码时放在旁边当字典查：张量操作、`nn` 模块、数据集、transforms、优化器、训练/推理模板、保存加载、TensorBoard、常见报错。

---

## 1. 导入约定

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms, datasets, models
```

---

## 2. Tensor 速查

### 2.1 创建

```python
torch.tensor([1.0, 2.0])                    # 从列表创建
torch.zeros(2, 3) / torch.ones(2, 3)
torch.empty(2, 3)                           # 未初始化
torch.eye(3)                                # 单位矩阵
torch.arange(0, 10, 2)                      # 步长序列
torch.linspace(0, 1, 5)                     # 均分
torch.rand(2, 3)                            # [0,1) 均匀
torch.randn(2, 3)                           # 标准正态
torch.randint(0, 10, (2, 3))                # 随机整数
torch.from_numpy(np_array)                  # 从 NumPy 创建（共享内存）
torch.manual_seed(42)                       # 固定随机种子
```

### 2.2 属性与转换

```python
x.shape            # 形状
x.dtype            # 数据类型
x.device           # 所在设备
x.size(0)          # 第 0 维大小（等同于 x.shape[0]）
x.numel()          # 元素总数
x.float() / x.long() / x.int() / x.bool()
x.to(device)       # 迁移设备，如 x.to("cuda")
x.cpu().numpy()    # 转 NumPy（GPU 先 cpu）
x.item()           # 单元素张量 -> Python 标量
x.detach()         # 从计算图剥离
x.clone()          # 深拷贝
x.requires_grad    # 是否追踪梯度
x.grad             # 梯度
```

### 2.3 形状与拼接

```python
x.view(3, 4)                  # 变形（要求连续）
x.reshape(2, 2, 3)            # 变形（更通用）
x.flatten(1)                  # 从第 1 维展平：(N,C,H,W) -> (N, C*H*W)
x.unsqueeze(0)                # 增加维度
x.squeeze()                   # 去掉所有大小为 1 的维
x.squeeze(1)                  # 去掉指定维
x.permute(2, 0, 1)            # 重排维度：HWC -> CHW
x.transpose(1, 2)             # 交换两个维度
torch.cat([a, b], dim=0)      # 沿已有维拼接
torch.stack([a, b], dim=0)    # 新维堆叠
```

### 2.4 数学与统计

```python
a + b; a - b; a * b; a / b      # 逐元素运算
a @ b; torch.matmul(a, b)       # 矩阵乘法
torch.exp(x); torch.log(x); torch.sqrt(x)
torch.clamp(x, 0, 1)            # 截断到区间
x.sum(); x.sum(dim=1)
x.mean(); x.mean(dim=0, keepdim=True)
x.max(); x.max(dim=1)           # 后者返回 (values, indices)
x.argmax(dim=1)                 # 最大值下标
torch.topk(x, k=5, dim=1)       # 前 k 大 (values, indices)
torch.softmax(logits, dim=1)    # 概率分布
torch.maximum(a, b)             # 逐元素最大值
```

### 2.5 索引

```python
x[0]; x[:, 1]; x[0, 1]; x[1:3]
x[mask]                         # 布尔掩码筛选
x[x > 0.5] = 0.5                # 条件赋值
```

---

## 3. `nn.Module` 与网络层

### 3.1 模块模板

```python
class MyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = MyNet().to(device)
```

### 3.2 层速查

| 层 | 构造 | 输入 → 输出 | 备注 |
| :--- | :--- | :--- | :--- |
| `nn.Linear` | `Linear(in_features, out_features, bias=True)` | `(N, in)` → `(N, out)` | 全连接 |
| `nn.Conv2d` | `Conv2d(in_ch, out_ch, kernel_size, stride=1, padding=0)` | `(N, Cin, H, W)` → `(N, Cout, OH, OW)` | 卷积 |
| `nn.MaxPool2d` | `MaxPool2d(kernel_size=2, stride=None, padding=0)` | 高宽各除以 2（k=2） | 无参数 |
| `nn.AvgPool2d` | `AvgPool2d(2)` | 同上 | 无参数 |
| `nn.ReLU` | `ReLU(inplace=False)` | 逐元素 `max(0,x)` | 无参数 |
| `nn.Sigmoid` | `Sigmoid()` | 逐元素 `1/(1+e^-x)` | 无参数 |
| `nn.LeakyReLU` | `LeakyReLU(0.01)` | 负区间小斜率 | 无参数 |
| `nn.Flatten` | `Flatten(start_dim=1, end_dim=-1)` | `(N, ...)` → `(N, flat)` | 可放进 Sequential |
| `nn.Dropout` | `Dropout(p=0.5)` | 训练随机置零，推理不丢 | `eval()` 自动关闭 |
| `nn.BatchNorm2d` | `BatchNorm2d(num_features)` | 形状不变 | 训练/推理行为不同 |
| `nn.Sequential` | `Sequential(layer1, layer2, ...)` | 顺序执行 | 可像列表索引 `model[0]` |

### 3.3 模型操作

```python
model.train() / model.eval()            # 切换训练/评估模式
model.to(device)                        # 移动模型
model.parameters()                      # 参数迭代器
model.named_parameters()                # (名字, 参数)
model.state_dict()                      # 参数字典
model.load_state_dict(state, strict=True)
sum(p.numel() for p in model.parameters())    # 参数总量
print(model)                            # 查看结构
for layer in model.children(): ...      # 遍历直接子模块
```

### 3.4 函数式接口

```python
import torch.nn.functional as F

F.relu(x)
F.max_pool2d(x, kernel_size=2)
F.conv2d(input, weight, bias=None, stride=1, padding=0)   # weight: [out, in, kH, kW]
F.linear(x, weight, bias)                                  # weight: [out, in]
F.softmax(x, dim=1)
F.cross_entropy(logits, targets)                           # 同 nn.CrossEntropyLoss
```

---

## 4. 数据加载与 transforms

### 4.1 Dataset & DataLoader

```python
class MyDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
    def __getitem__(self, idx):
        return x, y
    def __len__(self):
        return n


loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,          # 训练 True，验证/测试 False
    num_workers=0,         # Windows 先 0；多进程代码需放 __main__ 下
    drop_last=False,
    pin_memory=False,      # 有 GPU 可设 True
)
len(loader)                # batch 数
len(loader.dataset)        # 样本数

# 内置数据集
torchvision.datasets.CIFAR10(root="./dataset", train=True, download=True, transform=tf)
torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=tf)
datasets.ImageFolder(root="./flower_data/train", transform=tf)

dataset.classes            # ImageFolder 类别名列表
dataset.class_to_idx       # ImageFolder 类别名 -> 索引
```

### 4.2 transforms

```python
transforms.Compose([...])                  # 串联，按顺序执行
transforms.ToTensor()                      # PIL/ndarray -> Tensor，HWC->CHW，0-255->0-1
transforms.Normalize(mean, std)            # 必须在 ToTensor 之后
transforms.Resize((224, 224)) / Resize(256)
transforms.CenterCrop(224)
transforms.RandomCrop(224)
transforms.RandomResizedCrop(224, scale=(0.8, 1.0))
transforms.RandomHorizontalFlip(p=0.5)
transforms.RandomVerticalFlip(p=0.5)
transforms.RandomRotation(45)
transforms.ColorJitter(brightness=0.2, contrast=0.1, saturation=0.1, hue=0.1)
transforms.RandomGrayscale(p=0.1)
transforms.Grayscale(num_output_channels=1)
transforms.ToPILImage()
transforms.Lambda(lambda x: ...)
```

常用 ImageNet mean/std：

```python
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
```

---

## 5. 损失函数与优化器

```python
# 损失
nn.L1Loss()
nn.MSELoss()
nn.CrossEntropyLoss()               # logits (N,C) + int64 标签 (N,)
nn.NLLLoss()                        # LogSoftmax 输出 + int64 标签
nn.BCEWithLogitsLoss()              # 二分类/多标签，输入 logits

# 优化器
optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
optim.Adam(model.parameters(), lr=0.001)
optim.RMSprop(model.parameters(), lr=0.001)
optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)   # 带解耦权重衰减
optimizer.zero_grad()
optimizer.step()
optimizer.param_groups[0]["lr"]     # 当前学习率

# 调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
scheduler.step()                    # 每个 epoch 的 optimizer.step() 之后调用
```

---

## 6. 训练 / 评估 / 推理模板

### 6.1 训练 + 验证一个 epoch

```python
# 训练
model.train()
for imgs, labels in train_loader:
    imgs, labels = imgs.to(device), labels.to(device)

    outputs = model(imgs)
    loss = criterion(outputs, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 验证
model.eval()
total_loss, correct, total = 0.0, 0, 0
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

val_loss = total_loss / total
val_acc = correct / total
```

### 6.2 推理单张图片

```python
model.eval()
img = Image.open(path).convert("RGB")
x = infer_transform(img).unsqueeze(0).to(device)   # (C,H,W) -> (1,C,H,W)

with torch.no_grad():
    logits = model(x)                              # (1, num_classes)
    probs = torch.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)

print(pred.item(), conf.item())
```

### 6.3 断点续训

```python
checkpoint = torch.load("checkpoint.pth", map_location=device, weights_only=False)
model.load_state_dict(checkpoint["state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"] + 1
```

---

## 7. 模型保存与加载

```python
# 推荐：state_dict
torch.save(model.state_dict(), "model.pth")
model = MyNet().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device, weights_only=True))

# checkpoint
torch.save({
    "epoch": epoch,
    "best_acc": best_acc,
    "state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
}, "checkpoint.pth")

# 整个模型（可信来源才用）
torch.save(model, "whole_model.pth")
model = torch.load("whole_model.pth", weights_only=False)

# 预训练模型（torchvision）
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 102)

vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
vgg.classifier[6] = nn.Linear(vgg.classifier[6].in_features, 10)

# 冻结 / 解冻
for p in model.parameters():
    p.requires_grad = False      # 冻结
for p in model.parameters():
    p.requires_grad = True       # 解冻
```

| 任务 | 推荐权重枚举 |
| :--- | :--- |
| ResNet18 | `models.ResNet18_Weights.DEFAULT` |
| ResNet50 | `models.ResNet50_Weights.DEFAULT` |
| VGG16 | `models.VGG16_Weights.DEFAULT` |
| MobileNetV3-Small | `models.MobileNet_V3_Small_Weights.DEFAULT` |
| EfficientNet-B0 | `models.EfficientNet_B0_Weights.DEFAULT` |

---

## 8. TensorBoard 速查

```python
writer = SummaryWriter("logs_train")
writer.add_scalar("train_loss", loss.item(), global_step)
writer.add_scalar("test_accuracy", acc, epoch)
writer.add_image("input", img_tensor, global_step)                     # Tensor: CHW
writer.add_image("input_hwc", img_np, global_step, dataformats="HWC")  # ndarray: HWC
writer.close()
```

```bash
tensorboard --logdir=logs_train --port=6007
```

注意事项：

- 图片若是 Normalize 后的张量，先反归一化再写入；
- 每次实验一个子目录，避免曲线互相覆盖；
- 同一个 tag 在同一个 run 里画一条曲线。

---

## 9. 常见报错速查

| 报错 / 现象 | 原因 | 解决 |
| :--- | :--- | :--- |
| `mat1 and mat2 shapes cannot be multiplied` | Linear 输入维度和特征维度不匹配；改 `.fc` 时 `in_features` 写错 | 逐层 print shape；用 `model.fc.in_features` |
| `Expected all tensors to be on the same device` | 模型与数据设备不一致 | 都 `.to(device)` |
| `expected scalar type Long but found Float` | `CrossEntropyLoss` 标签不是 int64 | `labels.long()` 或检查 Dataset 标签类型 |
| `Target size ... must be the same as input size` | MSELoss 输入和标签形状不一致 | `pred.squeeze()` / 对齐形状 |
| `Given groups=1, weight of size ..., expected input ... to have ... channels` | Conv2d 的 `in_channels` 与输入通道数不一致 | 检查首层通道与数据通道（RGB=3，灰度=1） |
| `CUDA out of memory` | 显存不够 | 降 batch_size、验证加 `no_grad`、删中间变量 |
| `Can't get attribute 'MyNet'`（加载整个模型时） | 加载脚本里没有定义同名模型类 | 优先保存 `state_dict`；或保证类定义一致 |
| `UnpicklingError` / `weights_only` 相关 | 新版 `torch.load` 默认 `weights_only=True` | 优先 `state_dict`；可信完整模型显式 `weights_only=False` |
| `RuntimeError: Error(s) in loading state_dict ... Missing key(s)` | 模型结构和权重不匹配 | 只加载主干权重；检查是否改过层名/层数 |
| 训练 loss 是 `nan` | 学习率过大、输入未归一化、除零 | 降 lr、加 Normalize、`torch.autograd.set_detect_anomaly(True)` 定位 |
| 验证准确率一直不变 | 忘记 `model.eval()` / 梯度没清零 / 学习率问题 | 按第 9 章排错清单逐项检查 |
| `UserWarning: lr_scheduler.step() before optimizer.step()` | 调度器调用顺序/位置不对 | `optimizer.step()` 后再在每个 epoch 末 `scheduler.step()` |
| `The parameter 'pretrained' is deprecated` | torchvision 旧 API | 用 `weights=..._Weights.DEFAULT` |

---

## 10. 固定随机种子（复现实验）

```python
import random
import numpy as np
import torch


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 可选：让 cuDNN 结果更确定（会牺牲一点性能）
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
```
