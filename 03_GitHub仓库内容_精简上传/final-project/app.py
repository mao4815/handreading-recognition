"""
app.py
手写数字 / 字母识别 Web 后端。

数字使用 MNIST 专用模型，字母使用 EMNIST Letters 专用模型，
避免 36 类模型在数字和字母之间互相干扰。
"""

import os
from io import BytesIO

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from scipy import ndimage
from torchvision import transforms

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MEAN = (0.1307,)
STD = (0.3081,)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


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


def _load_model(model_class, filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"找不到模型文件：{filename}")
    model = model_class().to(device)
    model.load_state_dict(torch.load(filename, map_location=device))
    model.eval()
    return model


# 项目根目录直接运行时模型在当前目录；GitHub 结构下模型在 models/ 目录。
MODEL_DIR = "models" if os.path.isdir("models") else "."

digit_model = _load_model(DigitNet, os.path.join(MODEL_DIR, "digit_cnn.pth"))

# 优先使用加入字体样本后训练出的混合字母模型
LETTER_MODEL_PATH = (
    os.path.join(MODEL_DIR, "letter_cnn_mixed.pth")
    if os.path.exists(os.path.join(MODEL_DIR, "letter_cnn_mixed.pth"))
    else os.path.join(MODEL_DIR, "letter_cnn.pth")
)
letter_model = _load_model(LetterNet, LETTER_MODEL_PATH)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def preprocess(image):
    """
    从手机照片中提取单个手写字符。

    支持黑笔、蓝笔等深色笔迹：
    - 彩色笔迹用 HSV 饱和度找；
    - 黑色笔迹用亮度找；
    - 去掉贴边的大块背景和纸张背面的浅色透字；
    - 最后缩放到 28×28 黑底白字。
    """
    # 透明 PNG 先铺白底
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)

    image = ImageOps.exif_transpose(image).convert("RGB")

    hsv = image.convert("HSV")
    _, s, v = hsv.split()
    s_arr = np.asarray(s)
    v_arr = np.asarray(v)

    # 彩色笔迹：饱和度高；黑色笔迹：亮度低
    mask = ((s_arr > 45) & (v_arr < 245)) | (v_arr < 110)
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    if min(mask.shape) > 200:
        mask = ndimage.binary_opening(mask, structure=np.ones((2, 2), dtype=bool))

    height, width = mask.shape
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    objects = ndimage.find_objects(labels)

    candidates = []
    for index, sl in enumerate(objects, start=1):
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        area = int((labels[sl] == index).sum())
        touches_border = (
            x0 <= 2 or y0 <= 2 or x1 >= width - 2 or y1 >= height - 2
        )
        too_large = area > 0.30 * width * height
        if area >= 40 and not touches_border and not too_large:
            candidates.append((area, index, x0, y0, x1, y1))

    candidates.sort(reverse=True)
    if not candidates:
        raise ValueError("没有检测到字符，请上传对比更明显的图片")

    area, main_id, x0, y0, x1, y1 = candidates[0]

    # 合并主字符附近的小部件，例如 i、j 的点
    margin_x = int(0.18 * (x1 - x0))
    margin_y = int(0.18 * (y1 - y0))
    ex0, ey0 = max(0, x0 - margin_x), max(0, y0 - margin_y)
    ex1, ey1 = min(width, x1 + margin_x), min(height, y1 + margin_y)

    selected = {main_id}
    for a, index, cx0, cy0, cx1, cy1 in candidates[1:]:
        # 只要和主字符的扩展区域有重叠就合并，避免漏掉 H 的右竖等分离笔画
        if (
            a >= 20
            and cx0 <= ex1
            and cx1 >= ex0
            and cy0 <= ey1
            and cy1 >= ey0
        ):
            selected.add(index)

    union = np.zeros_like(mask, dtype=bool)
    for index in selected:
        union |= labels == index

    ys, xs = np.where(union)
    ux0, ux1 = xs.min(), xs.max() + 1
    uy0, uy1 = ys.min(), ys.max() + 1

    # 彩色笔迹用饱和度，黑色笔迹用暗度，统一变成“亮字符”
    ink = np.maximum(255 - v_arr, s_arr).astype(np.uint8)
    ink_crop = ink[uy0:uy1, ux0:ux1].copy()
    mask_crop = union[uy0:uy1, ux0:ux1]
    ink_crop[~mask_crop] = 0

    char = Image.fromarray(ink_crop, mode="L")
    char_width, char_height = char.size
    scale = 20.0 / max(char_width, char_height)
    new_width = max(1, int(char_width * scale))
    new_height = max(1, int(char_height * scale))
    char = char.resize((new_width, new_height), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(char, ((28 - new_width) // 2, (28 - new_height) // 2))

    try:
        canvas.save(os.path.join(app.static_folder, "last_input.png"))
    except OSError:
        pass

    return canvas


def _make_views(canvas):
    views = [canvas]
    for angle in (-8, 8):
        views.append(canvas.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0))
    for dx in (-1, 1):
        shifted = Image.new("L", (28, 28), 0)
        shifted.paste(canvas, (dx, 0))
        views.append(shifted)
    return views


def _predict_probabilities(model, canvas):
    views = _make_views(canvas)
    batch = torch.stack([transform(view) for view in views]).to(device)
    with torch.no_grad():
        outputs = model(batch)
        probabilities = F.softmax(outputs, dim=1)
    return probabilities.mean(dim=0, keepdim=True)


def _predict_labels(mode, canvas):
    """返回 top-1 字符、置信度和 top-3 候选。"""
    if mode == "letter":
        probabilities = _predict_probabilities(letter_model, canvas)
        class_names = LETTERS
    else:
        probabilities = _predict_probabilities(digit_model, canvas)
        class_names = DIGITS

    values, indices = torch.topk(probabilities, k=3, dim=1)
    top3 = [
        {
            "char": class_names[index.item()],
            "confidence": round(value.item() * 100, 2),
        }
        for value, index in zip(values[0], indices[0])
    ]
    confidence = top3[0]["confidence"]
    return top3[0]["char"], confidence, top3


@app.route("/", methods=["GET"])
def index():
    return render_template("game.html")


@app.route("/classic", methods=["GET"])
def classic():
    return render_template("index.html", mode="digit")


@app.route("/predict", methods=["POST"])
def predict():
    mode = request.form.get("mode", "digit")
    if mode not in ("digit", "letter"):
        mode = "digit"

    file = request.files.get("file")
    if file is None or not file.filename:
        return render_template("index.html", error="请选择一张图片", mode=mode)

    try:
        image_bytes = file.read()
        if not image_bytes:
            return render_template("index.html", error="上传的文件为空", mode=mode)

        image = Image.open(BytesIO(image_bytes))
        image.load()

        canvas = preprocess(image)
        result, confidence, _ = _predict_labels(mode, canvas)

        return render_template(
            "index.html",
            result=result,
            confidence=confidence,
            mode=mode,
        )

    except Exception as error:
        return render_template("index.html", error=f"图片处理失败：{error}", mode=mode)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """给手写街机前端使用的 JSON 接口。"""
    mode = request.form.get("mode", "digit")
    if mode not in ("digit", "letter"):
        mode = "digit"

    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify(ok=False, error="请先画一个字符"), 400

    try:
        image_bytes = file.read()
        if not image_bytes:
            return jsonify(ok=False, error="画板是空的"), 400

        image = Image.open(BytesIO(image_bytes))
        image.load()
        canvas = preprocess(image)
        result, confidence, top3 = _predict_labels(mode, canvas)

        return jsonify(
            ok=True,
            result=result,
            confidence=confidence,
            top3=top3,
            mode=mode,
        )
    except Exception as error:
        return jsonify(ok=False, error=f"识别失败：{error}"), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
