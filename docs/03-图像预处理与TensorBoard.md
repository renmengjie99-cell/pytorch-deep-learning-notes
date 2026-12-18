# 03 图像预处理 transforms 与 TensorBoard 可视化

> 目标：掌握 `torchvision.transforms` 的常用操作，知道训练集和验证集各自该用什么变换；学会用 TensorBoard 观察 loss / accuracy / 图片。

---

## 1. 为什么需要 transforms

模型只能吃 `float32` 的 `(C, H, W)` 张量，而图片刚读进来是 PIL Image（`H×W×C`、0–255 整数）。`transforms` 负责：

1. **格式转换**：PIL Image / NumPy → Tensor；
2. **尺寸统一**：不同尺寸的图片缩放到同一大小；
3. **数值标准化**：像素值缩放到合理范围，让训练更稳；
4. **数据增强**：训练时随机翻转、裁剪、旋转、调色，扩充数据多样性。

---

## 2. 最核心的两个：`ToTensor` 与 `Normalize`

### 2.1 `ToTensor()`

```python
from PIL import Image
from torchvision import transforms

img = Image.open("dataset/train/ants_image/0013035.jpg")   # 可能是 RGB，也可能是 RGBA
img = img.convert("RGB")                                    # 统一成 3 通道

to_tensor = transforms.ToTensor()
img_tensor = to_tensor(img)

print(type(img_tensor))            # <class 'torch.Tensor'>
print(img_tensor.shape)            # torch.Size([3, H, W])
print(img_tensor.dtype)            # torch.float32
print(img_tensor.min().item(), img_tensor.max().item())   # 0.0 ~ 1.0
```

`ToTensor()` 做了三件事：

| 变化 | 转换前（PIL） | 转换后（Tensor） |
| :--- | :--- | :--- |
| 维度顺序 | `(H, W, C)` | `(C, H, W)` |
| 数据类型 | `uint8` | `float32` |
| 数值范围 | `[0, 255]` | `[0, 1]` |

### 2.2 `Normalize(mean, std)`

按通道做标准化：

```text
output[c] = (input[c] - mean[c]) / std[c]
```

```python
norm = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],   # ImageNet 数据集上统计的 RGB 均值
    std=[0.229, 0.224, 0.225]     # ImageNet 数据集上统计的 RGB 标准差
)

# Normalize 的输入必须是 Tensor，所以要放在 ToTensor 后面
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

几点说明：

- 自己从零训练的小数据集（CIFAR-10 等）常用 `mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]`，相当于把 `[0, 1]` 映射到 `[-1, 1]`；
- 使用 **ImageNet 预训练模型**时，必须使用 ImageNet 的 mean/std，否则预训练特征会“水土不服”；
- `Normalize` 之后张量里的值可能为负数，直接可视化颜色会异常，展示时要**反归一化**。

```python
# 反归一化，把 Tensor 还原成可显示的 NumPy 图像 (H, W, C)
import numpy as np

def im_convert(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    image = tensor.detach().cpu().clone().numpy().squeeze()
    image = image.transpose(1, 2, 0)          # CHW -> HWC
    image = image * np.array(std) + np.array(mean)
    image = np.clip(image, 0, 1)
    return image
```

---

## 3. 常用 transforms 清单

### 3.1 组合：`Compose`

`Compose([...])` 按列表顺序依次执行，前一步的输出是后一步的输入：

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
```

> 顺序原则：**几何变换（Resize / Crop / Flip / Rotation）→ 颜色变换（ColorJitter / Grayscale）→ `ToTensor()` → `Normalize()`**。`Normalize` 只能接收 Tensor，所以必须放在 `ToTensor` 之后。

### 3.2 几何变换

| Transform | 写法示例 | 作用 / 备注 |
| :--- | :--- | :--- |
| `Resize` | `Resize((256, 256))` | 缩放到指定高宽；`Resize(256)` 表示短边缩放到 256，长边等比缩放 |
| `RandomCrop` | `RandomCrop((224, 224))` | 随机位置裁剪，训练增强常用 |
| `CenterCrop` | `CenterCrop(224)` | 从中心裁剪，验证/测试常用 |
| `RandomResizedCrop` | `RandomResizedCrop(224, scale=(0.8, 1.0))` | 随机比例裁剪再缩放，分类训练很常用 |
| `RandomHorizontalFlip` | `RandomHorizontalFlip(p=0.5)` | 随机水平翻转 |
| `RandomVerticalFlip` | `RandomVerticalFlip(p=0.5)` | 随机垂直翻转（自然图片慎用，文字/数字场景可能改变语义） |
| `RandomRotation` | `RandomRotation(45)` | 在 `[-45°, 45°]` 内随机旋转；也可传 `(-30, 30)` |
| `RandomGrayscale` | `RandomGrayscale(p=0.025)` | 以一定概率转灰度图（3 通道时 R=G=B） |

### 3.3 颜色变换

```python
transforms.ColorJitter(
    brightness=0.2,   # 亮度
    contrast=0.1,     # 对比度
    saturation=0.1,   # 饱和度
    hue=0.1           # 色相
)

transforms.Grayscale(num_output_channels=1)   # 强制灰度；填 3 则三通道值相同
```

### 3.4 类型转换与自定义

```python
transforms.ToPILImage()                 # Tensor / ndarray -> PIL Image，方便展示
transforms.Lambda(lambda x: x.rotate(30))   # 自定义简单操作
```

`ToPILImage` 常用来查看 ToTensor 之后的图片，或者在验证集里把张量还原成图片可视化。

### 3.5 `transforms.v2`（了解）

新版 torchvision 提供 `torchvision.transforms.v2`，支持对图片 + 检测框/分割掩码联合做变换，API 与 `v1` 基本兼容。入门阶段先用经典 `transforms` 即可，做目标检测/分割时再迁移到 `v2`。

---

## 4. 训练集 vs 验证/测试集

一个非常常见的规范写法：

```python
from torchvision import transforms

# 训练集：随机增强，增加多样性、缓解过拟合
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.1, saturation=0.1, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# 验证 / 测试集：确定性处理，保证评估结果稳定
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
```

三条原则：

1. **随机增强只加在训练集**；验证集、测试集、推理必须用完全确定的处理；
2. **训练、验证、推理的均值方差和输入尺寸必须一致**；
3. 增强方式要符合任务语义：猫狗分类可以水平翻转，数字/文字识别通常不适合翻转和任意旋转。

课程实战中花卉数据还用过这样的训练增强（可作为参考）：

```python
transforms.Compose([
    transforms.RandomRotation(45),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.1, saturation=0.1, hue=0.1),
    transforms.RandomGrayscale(p=0.025),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
```

> 注意 `RandomRotation(45)` 之后再 `CenterCrop(224)`，如果原图没有先放大，旋转后的四角可能出现填充区域。更稳妥的顺序是 `Resize(256)` → `RandomRotation`/`RandomResizedCrop` → `ToTensor` → `Normalize`。

---

## 5. TensorBoard：看见训练过程

TensorBoard 原来属于 TensorFlow，PyTorch 通过 `torch.utils.tensorboard.SummaryWriter` 无缝接入。它能把 loss、accuracy、图片、模型结构等写进事件文件，在浏览器里实时查看。

### 5.1 记录标量 `add_scalar`

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("logs")

for i in range(100):
    # add_scalar(tag, scalar_value, global_step)
    writer.add_scalar("y=2x", 2 * i, i)

writer.close()
```

启动查看：

```bash
tensorboard --logdir=logs --port=6007
```

浏览器打开终端提示的地址（默认 `http://localhost:6007/`）。

### 5.2 记录图片 `add_image`

```python
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import numpy as np

writer = SummaryWriter("logs")

image_path = "dataset/train/ants_image/0013035.jpg"
img_pil = Image.open(image_path)
img_array = np.array(img_pil)       # HWC，uint8

# 注意 dataformats='HWC'：NumPy/PIL 图像是 HWC
writer.add_image("test", img_array, 1, dataformats="HWC")

# Tensor 图像默认被视为 CHW，不需要写 dataformats（或写 'CHW'）
img_tensor = transforms.ToTensor()(img_pil)
writer.add_image("tensor_img", img_tensor, 1)

writer.close()
```

常见坑：

| 现象 | 原因 | 解决 |
| :--- | :--- | :--- |
| `add_image` 报维度相关错误或颜色错乱 | NumPy 数组是 HWC 但没声明 | 传 `dataformats="HWC"` |
| 图片颜色发紫 / 发灰 | 对 Normalize 之后的 Tensor 直接显示 | 先反归一化再 `add_image` |
| TensorBoard 里看不到曲线 | `--logdir` 指错目录 / 没执行 `writer.close()` | 检查 path，关闭 writer，重启 tensorboard |
| 多个实验混在一起 | 都写进同一个 `logs` 子目录 | 每次实验新建目录，如 `logs/exp_sgd_lr001`，`--logdir=logs` 查看全部 |

### 5.3 在训练循环里记录 loss 与 accuracy

```python
writer = SummaryWriter("logs_train")

for epoch in range(10):
    # ... 训练 ...

    writer.add_scalar("train_loss", train_loss, epoch)
    writer.add_scalar("test_loss", test_loss, epoch)
    writer.add_scalar("test_accuracy", test_accuracy, epoch)

writer.close()
```

> `global_step` 传 epoch 数就是“每轮一个点”，传 iteration 数就是“每 N 步一个点”。同一个 tag 的数据会画在同一条曲线上。

---

## 6. 本章小结

- `ToTensor()`：HWC→CHW、uint8→float32、0–255→0–1；
- `Normalize()`：按通道 `(x - mean) / std`，只能放在 `ToTensor()` 之后；
- 训练集用随机增强，验证/测试集用确定性变换，三者（含推理）预处理必须一致；
- TensorBoard 用 `SummaryWriter` 写 `add_scalar` / `add_image`，终端 `tensorboard --logdir=logs` 查看；
- 写进 TensorBoard 的归一化图片要先反归一化。

---

## 自测题

1. `ToTensor()` 具体做了哪三件事？
2. 为什么 `Normalize` 必须放在 `ToTensor()` 后面？
3. 用 ImageNet 预训练的 ResNet 做自己的分类任务，验证集 transform 里的 mean/std 应该填什么？
4. 训练集为什么可以加随机翻转，而验证集不能加？
5. `writer.add_image("x", np_array, 1)` 报维度错误，最可能的原因是什么？
6. TensorBoard 中曲线颜色异常（图片发灰/发紫）通常是什么原因？

> 参考答案要点：1. HWC→CHW、uint8→float32、除以 255 到 [0,1]；2. `Normalize` 只接收 Tensor 并按通道计算；3. 必须填 ImageNet 的 `[0.485,0.456,0.406]` / `[0.229,0.224,0.225]`；4. 验证集要保证每次评估结果确定可比，随机增强会引入噪声；5. 忘了写 `dataformats="HWC"`；6. 直接显示了 Normalize 后的张量，需要先乘 std 加 mean 反归一化。
