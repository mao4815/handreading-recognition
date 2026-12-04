"""
train.py
EMNIST 手写数字 + 字母识别训练脚本（36 分类）。

这次重点加强了：
1. 更接近手机拍照的数据增强：旋转、平移、缩放、剪切、透视、模糊、光照、反色。
2. 更稳的训练策略：15 个 epoch、标签平滑、AdamW、余弦学习率。
3. 仍然保存最佳模型：emnist_cnn.pth
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# 36 个类别的顺序：0~9，然后 A~Z
CLASS_NAMES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_INDEX = {char: index for index, char in enumerate(CLASS_NAMES)}

EMNIST_MEAN = (0.1307,)
EMNIST_STD = (0.3081,)

# Balanced 训练快；想用更多数据可以改成 "byclass"，但会慢 5~6 倍。
SPLIT = "balanced"


class RemapLabels(Dataset):
    """
    把 EMNIST 原始标签映射成 36 类。

    EMNIST Balanced 原始是 47 类：
    10 个数字 + 26 个大写字母 + 11 个小写字母。
    这里把字母统一转成大写，所以 a 和 A 会合并成同一类。
    """

    def __init__(self, dataset, label_map):
        self.dataset = dataset
        self.label_map = label_map

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image, self.label_map[label]

    def __len__(self):
        return len(self.dataset)


class Net(nn.Module):
    """2 层卷积 + 2 层全连接，输出 36 类。"""

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, len(CLASS_NAMES))

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def main():
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    # 训练集增强：模拟手机拍照时字写歪、位置偏、大小变化、
    # 镜头透视、轻微模糊、光照不均、白底/黑底两种情况。
    train_transform = transforms.Compose([
        transforms.RandomRotation(degrees=15, fill=0),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.15, 0.15),
            scale=(0.8, 1.2),
            shear=8,
            fill=0,
        ),
        transforms.RandomPerspective(
            distortion_scale=0.2,
            p=0.3,
            fill=0,
        ),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))],
            p=0.2,
        ),
        transforms.RandomAutocontrast(p=0.2),
        transforms.RandomInvert(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(EMNIST_MEAN, EMNIST_STD),
    ])

    # 测试集只做基础处理，不加随机增强。
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(EMNIST_MEAN, EMNIST_STD),
    ])

    base_train = datasets.EMNIST(
        root="./data",
        split=SPLIT,
        train=True,
        download=True,
        transform=train_transform,
    )
    base_test = datasets.EMNIST(
        root="./data",
        split=SPLIT,
        train=False,
        download=True,
        transform=test_transform,
    )

    # 把原始标签统一映射到 36 类。
    label_map = [CHAR_TO_INDEX[c.upper()] for c in base_train.classes]

    train_dataset = RemapLabels(base_train, label_map)
    test_dataset = RemapLabels(base_test, label_map)

    print(f"EMNIST 原始类别数：{len(base_train.classes)}")
    print(f"合并后类别数：{len(CLASS_NAMES)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    model = Net().to(device)

    # 标签平滑可以减轻模型对相似字符的过度自信。
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # AdamW + weight_decay 比普通 Adam 更不容易过拟合。
    optimizer = optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4,
    )

    epochs = 15
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    best_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs}，"
                    f"第 {batch_idx + 1}/{len(train_loader)} 批，"
                    f"损失：{running_loss / 100:.4f}"
                )
                running_loss = 0.0

        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        print(f"Epoch {epoch + 1}/{epochs} 测试准确率：{accuracy:.2f}%")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), "emnist_cnn.pth")
            print(f"已保存最佳模型：{best_accuracy:.2f}%")

        scheduler.step()

    print(f"训练完成，最佳测试准确率：{best_accuracy:.2f}%")
    print("模型文件：emnist_cnn.pth")


if __name__ == "__main__":
    main()