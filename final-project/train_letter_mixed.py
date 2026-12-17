import os
import random

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import datasets, transforms

from train_letter import LetterNet

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MEAN = (0.1307,)
STD = (0.3081,)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models" if os.path.isdir("models") else "."
os.makedirs(MODEL_DIR, exist_ok=True)
FONT_DIR = r"C:\Windows\Fonts"
FONT_NAMES = [
    "arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf",
    "segoeui.ttf", "segoeuib.ttf", "times.ttf", "timesbd.ttf",
    "georgia.ttf", "georgiab.ttf", "verdana.ttf", "verdanab.ttf",
    "tahoma.ttf", "tahomabd.ttf", "trebuc.ttf", "trebucbd.ttf",
    "consola.ttf", "consolab.ttf", "cour.ttf", "impact.ttf",
    "comic.ttf", "comicbd.ttf",
]
FONTS = [os.path.join(FONT_DIR, n) for n in FONT_NAMES if os.path.exists(os.path.join(FONT_DIR, n))]


def render_char(char, font_path, size, thin=False):
    font = ImageFont.truetype(font_path, size)
    image = Image.new("L", (96, 96), 0)
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((96 - w) / 2 - bbox[0], (96 - h) / 2 - bbox[1]), char, font=font, fill=255)
    bbox = image.getbbox()
    if bbox is None:
        return None
    image = image.crop(bbox)
    if thin:
        image = image.filter(ImageFilter.MinFilter(3))
        bbox = image.getbbox()
        if bbox is None:
            return None
        image = image.crop(bbox)
    w, h = image.size
    scale = 20.0 / max(w, h)
    image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    out = Image.new("L", (28, 28), 0)
    out.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
    return out


class SyntheticLetters(Dataset):
    def __init__(self, transform, copies=12):
        self.transform = transform
        self.items = []
        for i, char in enumerate(LETTERS):
            for font in FONTS:
                for _ in range(copies):
                    self.items.append((char, i, font))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        char, label, font = self.items[index]
        image = render_char(char, font, random.choice([44, 50, 56]), thin=random.random() < 0.5)
        if image is None:
            image = Image.new("L", (28, 28), 0)
        return self.transform(image), label


def evaluate_emnist(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return 100 * correct / total


def main():
    random.seed(42)
    torch.manual_seed(42)

    train_tf = transforms.Compose([
        transforms.RandomRotation(12, fill=0),
        transforms.RandomAffine(0, translate=(0.12, 0.12), scale=(0.8, 1.2), shear=8, fill=0),
        transforms.RandomPerspective(0.2, p=0.3, fill=0),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    synth = SyntheticLetters(train_tf, copies=12)
    emnist_train = datasets.EMNIST(
        root="./data", split="letters", train=True, download=True,
        transform=train_tf, target_transform=lambda y: y - 1,
    )
    emnist_subset = torch.utils.data.Subset(emnist_train, list(range(0, len(emnist_train), 4)))
    train_ds = ConcatDataset([synth, emnist_subset])
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)

    emnist_test = datasets.EMNIST(
        root="./data", split="letters", train=False, download=True,
        transform=test_tf, target_transform=lambda y: y - 1,
    )
    test_loader = DataLoader(emnist_test, batch_size=256, shuffle=False, num_workers=0)

    model = LetterNet().to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    epochs = 10
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_score = -1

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
        acc = evaluate_emnist(model, test_loader)
        print(f"epoch {epoch+1} EMNIST {acc:.2f}%", flush=True)
        if acc > best_score:
            best_score = acc
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "letter_cnn_mixed.pth"))
            print(f"saved mixed best {best_score:.2f}", flush=True)
        scheduler.step()
    print("done best", best_score, flush=True)


if __name__ == "__main__":
    main()
