import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN = (0.1307,)
STD = (0.3081,)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models" if os.path.isdir("models") else "."
os.makedirs(MODEL_DIR, exist_ok=True)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class LetterNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 26)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def main():
    torch.manual_seed(42)
    train_tf = transforms.Compose([
        transforms.RandomRotation(12, fill=0),
        transforms.RandomAffine(0, translate=(0.12, 0.12), scale=(0.8, 1.2), shear=8, fill=0),
        transforms.RandomPerspective(0.2, p=0.3, fill=0),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
        transforms.RandomAutocontrast(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_ds = datasets.EMNIST(
        root="./data",
        split="letters",
        train=True,
        download=True,
        transform=train_tf,
        target_transform=lambda y: y - 1,
    )
    test_ds = datasets.EMNIST(
        root="./data",
        split="letters",
        train=False,
        download=True,
        transform=test_tf,
        target_transform=lambda y: y - 1,
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    model = LetterNet().to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    epochs = 10
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best = 0.0

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item()
            if (i + 1) % 100 == 0:
                print(f"epoch {epoch+1}/{epochs} batch {i+1}/{len(train_loader)} loss {running/100:.4f}", flush=True)
                running = 0.0
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x).argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()
        acc = 100 * correct / total
        print(f"epoch {epoch+1} test {acc:.2f}%", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "letter_cnn.pth"))
            print(f"saved best {best:.2f}%", flush=True)
        scheduler.step()
    print("done best", best, flush=True)


if __name__ == "__main__":
    main()
