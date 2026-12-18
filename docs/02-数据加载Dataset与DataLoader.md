# 02 数据加载 Dataset 与 DataLoader

> 目标：学会把“一堆图片 + 标签”包装成 PyTorch 能用的数据集，并用 `DataLoader` 按 batch 喂给模型。

---

## 1. 先理解两个角色

| 组件 | 负责什么 | 一句话类比 |
| :--- | :--- | :--- |
| `Dataset` | 定义 **单个样本怎么取**：给一个下标 `idx`，返回 `(样本, 标签)` | 仓库管理员，你报编号他取一件货 |
| `DataLoader` | 负责 **批量取、打乱、并行加载**：把 `Dataset` 变成一个个 batch | 打包流水线，一次给你一箱货 |

一个最小训练流程的数据流：

```text
文件夹里的图片
    ↓ Dataset.__getitem__(idx)
(PIL Image, label)
    ↓ transform（ToTensor、Normalize 等）
(Tensor[C,H,W], label)
    ↓ DataLoader(batch_size=32, shuffle=True)
(Tensor[N,C,H,W], Tensor[N])
    ↓
model(inputs)
```

---

## 2. 自定义 Dataset

### 2.1 三个必须实现的方法

```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, root_dir):
        # 1. 初始化：记录路径、读取文件列表等（只做轻量操作）
        ...

    def __getitem__(self, idx):
        # 2. 根据下标返回第 idx 个样本和标签
        ...

    def __len__(self):
        # 3. 返回样本总数
        ...
```

### 2.2 蚂蚁 / 蜜蜂二分类数据集

目录结构（`ants` 和 `bees` 各 124 张训练图，验证集各 70 张）：

```text
dataset/
├── train/
│   ├── ants_image/   # 文件名如 0013035.jpg
│   └── bees_image/   # 文件名如 16838672_9a3f0a0f6c.jpg
└── val/
    ├── ants_image/
    └── bees_image/
```

用 `Dataset` 读取训练集：

```python
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class AntsBeesDataset(Dataset):
    """按“类别文件夹”读取图片的二分类数据集"""

    def __init__(self, root_dir, label_dir, transform=None):
        """
        root_dir: 数据集根目录，例如 "dataset/train"
        label_dir: 类别文件夹名，例如 "ants_image"
        transform: 对 PIL 图片做的预处理/数据增强
        """
        self.root_dir = root_dir
        self.label_dir = label_dir
        self.transform = transform
        self.path = os.path.join(root_dir, label_dir)
        self.img_names = os.listdir(self.path)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.path, img_name)
        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        # 标签直接用文件夹名（真实项目建议映射成整数 0/1，见下节）
        label = self.label_dir
        return img, label

    def __len__(self):
        return len(self.img_names)


train_ants = AntsBeesDataset("dataset/train", "ants_image")
train_bees = AntsBeesDataset("dataset/train", "bees_image")

# Dataset 支持用 + 拼接（本质是 ConcatDataset）
train_dataset = train_ants + train_bees
print(len(train_dataset))          # 248
img, label = train_dataset[0]
print(type(img), label)            # <class 'PIL.Image.Image'> ants_image
```

两点细节：

- 不传 `transform` 时拿到的是 PIL Image，**DataLoader 无法直接把 PIL Image 拼成 batch 张量**，必须加 `ToTensor()`（见第 3 章）；
- 标签用字符串只适合教学演示，真正训练要映射成 `int64` 的类别索引。

### 2.3 加上 transform 与整数标签

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


class AntsBeesDataset(Dataset):
    def __init__(self, root_dir, label_dir, label_id, transform=None):
        self.img_dir = os.path.join(root_dir, label_dir)
        self.img_names = os.listdir(self.img_dir)
        self.transform = transform
        self.label = label_id          # ants -> 0, bees -> 1

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.label

    def __len__(self):
        return len(self.img_names)


ants = AntsBeesDataset("dataset/train", "ants_image", label_id=0, transform=transform)
bees = AntsBeesDataset("dataset/train", "bees_image", label_id=1, transform=transform)
dst = ants + bees

img, label = dst[0]
print(img.shape, img.dtype, label)  # torch.Size([3, 224, 224]) torch.float32 0
```

> `Image.open(...).convert("RGB")` 很重要：有些数据集里混有 RGBA 或灰度图，不转成 RGB 时统一 `ToTensor` 后通道数不一致，会在模型输入处报错。

---

## 3. DataLoader：按 batch 取数据

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(
    dataset=dst,
    batch_size=8,        # 每个 batch 的样本数
    shuffle=True,        # 每个 epoch 是否打乱顺序（训练集用 True，验证/测试集用 False）
    num_workers=0,       # 加载数据的子进程数；Windows 下先设为 0 最稳
    drop_last=False,     # 样本总数不能被 batch_size 整除时，是否丢掉最后一个不完整 batch
    pin_memory=False     # 有 GPU 时可以设为 True，加速 CPU→GPU 拷贝
)

for epoch in range(2):
    for batch_idx, (imgs, labels) in enumerate(train_loader):
        print(epoch, batch_idx, imgs.shape, labels.shape)
        # imgs: (N, C, H, W), labels: (N,)
        if batch_idx == 1:
            break
```

### 3.1 参数说明

| 参数 | 作用 | 建议 |
| :--- | :--- | :--- |
| `batch_size` | 一次取多少样本 | 常见 32 / 64 / 128；显存不够就调小；太小梯度噪声大 |
| `shuffle` | 每个 epoch 是否打乱 | 训练集 `True`；验证/测试 `False` |
| `num_workers` | 子进程加载数 | Linux 可试 2–8；Windows 下多进程要放在 `if __name__ == "__main__":` 中 |
| `drop_last` | 是否丢弃最后不足一个 batch 的数据 | 训练集样本少、有 BatchNorm 时可设 `True`；一般 `False` |
| `pin_memory` | 锁页内存 | 有 GPU 时设 `True` |

### 3.2 形状约定

假设有 248 张 224×224 彩色图，`batch_size=8`：

```text
len(train_loader.dataset) == 248
len(train_loader) == 31                 # ceil(248 / 8) = 31 个 batch
imgs.shape == (8, 3, 224, 224)          # N, C, H, W
labels.shape == (8,)                    # 8 个 int64 标签
```

这里的 248 张恰好能被 8 整除，所以 `drop_last` 不会影响它；如果样本数是 250，`drop_last=True` 时会变成 31 个 batch 并丢掉最后 2 个样本。

---

## 4. 内置数据集：CIFAR-10 与 MNIST

真实学习中大多数时候不需要自己写 `Dataset`，`torchvision.datasets` 已经提供了常用数据集：

```python
import torchvision
from torchvision import transforms

transform = transforms.Compose([
    transforms.ToTensor(),
])

train_set = torchvision.datasets.CIFAR10(
    root="./dataset",        # 下载/读取路径
    train=True,              # True=训练集，False=测试集
    download=True,           # 不存在时自动下载
    transform=transform
)

test_set = torchvision.datasets.CIFAR10(
    root="./dataset",
    train=False,
    download=True,
    transform=transform
)

print(len(train_set), len(test_set))   # 50000 10000
img, label = train_set[0]
print(img.shape, img.dtype, label)     # torch.Size([3, 32, 32]) torch.float32 6

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)
```

MNIST 同理，只是单通道 28×28：

```python
train_mnist = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    transform=transforms.ToTensor(),
    download=True
)
img, label = train_mnist[0]
print(img.shape)   # torch.Size([1, 28, 28])
```

> CIFAR-10 的 10 个类别顺序（`train_set.classes`）：`airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`。注意索引 6 是 frog，不是 dog——推理展示时不要按常识猜下标。

### 4.1 `ImageFolder`：按文件夹自动生成数据集

当数据按“每个类别一个文件夹”组织时，可以直接用 `datasets.ImageFolder`：

```text
flower_data/
├── train/
│   ├── 1/   # 类别 1 的图片
│   ├── 2/
│   └── ...  # 共 102 类
└── valid/
    ├── 1/
    ├── 2/
    └── ...
```

```python
from torchvision import datasets, transforms

train_data = datasets.ImageFolder(
    root="./flower_data/train",
    transform=transforms.Compose([transforms.ToTensor()])
)

print(len(train_data))                    # 样本数
print(train_data.classes[:5])             # 文件夹名列表（按字典序排序）
print(train_data.class_to_idx)            # 文件夹名 -> 索引
img, label = train_data[0]
print(img.shape, label)                   # torch.Size([3, H, W]) int
```

`ImageFolder` 的索引是**按文件夹名字典序排序后从 0 开始编号**，和文件夹名本身不一定一致——第 7 章花卉分类会重点讲这个坑。

---

## 5. 本章小结

- `Dataset` 三件套：`__init__` 记路径，`__getitem__` 取单样本，`__len__` 返回总数；
- `Dataset + Dataset` 可以拼接；`torch.utils.data.ConcatDataset` 是本质；
- `DataLoader` 负责 `batch_size`、`shuffle`、`num_workers`、`drop_last`；
- 自定义 Dataset 返回 PIL 图时必须配 `ToTensor()`，否则无法组成 batch 张量；
- 内置的 CIFAR-10 / MNIST / `ImageFolder` 覆盖了大多数入门场景。

---

## 自测题

1. `Dataset` 必须实现哪三个方法？各做什么？
2. 为什么验证集和测试集的 `shuffle` 通常设为 `False`？
3. `DataLoader` 里 `num_workers>0` 在 Windows 上运行报错，常见原因是什么？
4. `ImageFolder` 的类别索引是怎么确定的？和文件夹名字一定一致吗？
5. `Dataset` 返回 PIL Image 直接交给 DataLoader 会发生什么？怎么修复？
6. `batch_size` 太小和太大分别有什么问题？

> 参考答案要点：1. `__init__`/`__getitem__`/`__len__`；2. 保证评估结果稳定可复现，也方便对照；3. Windows 多进程启动方式不同，需要把训练代码放进 `if __name__ == "__main__":`，或先设 `num_workers=0`；4. 按文件夹名字典序排序后从 0 编号，和文件夹名包含的数字不一定一致；5. 默认 `collate_fn` 会把它们拼成列表而不是张量，模型无法处理，要加 `transforms.ToTensor()`；6. 太小梯度噪声大、训练不稳定；太大显存/内存吃紧，泛化也可能变差。
