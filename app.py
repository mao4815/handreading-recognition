"""
app.py
EMNIST 手写数字 / 字母识别 Web 后端。
"""

import os
from io import BytesIO

import torch
import torch.nn.functional as F
from flask import Flask, render_template, request
from PIL import Image, ImageOps
from torchvision import transforms

from train import CLASS_NAMES, EMNIST_MEAN, EMNIST_STD, Net

app = Flask(__name__)

# 1. 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Net().to(device)

MODEL_PATH = "emnist_cnn.pth"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "找不到 emnist_cnn.pth，请先运行 python train.py 训练模型"
    )

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# 2. 36 类映射
IDX_TO_CHAR = {index: char for index, char in enumerate(CLASS_NAMES)}

# 3. 易混淆字符纠错
# 强制数字优先：开启后 O/I/Z/S/B 会分别输出 0/1/2/5/8。
# 如果还需要识别这几个字母，把 FORCE_DIGIT_MAP 改成 False。
FORCE_DIGIT_MAP = True
CONFUSION_MAP = {
    "O": "0",
    "I": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
}

# 4. 与训练一致的归一化
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(EMNIST_MEAN, EMNIST_STD),
])


def _background_is_light(gray):
    """用出现次数最多的像素值判断背景是不是浅色。"""
    histogram = gray.histogram()
    most_common_value = max(range(256), key=lambda value: histogram[value])
    return most_common_value > 127


def _otsu_threshold(gray):
    """用 Otsu 算法自动计算二值化阈值。"""
    histogram = gray.histogram()
    total = sum(histogram)
    sum_total = sum(i * histogram[i] for i in range(256))

    weight_background = 0
    sum_background = 0
    best_threshold = 127
    best_variance = 0.0

    for threshold in range(256):
        weight_background += histogram[threshold]
        if weight_background == 0:
            continue

        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break

        sum_background += threshold * histogram[threshold]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground

        variance = (
            weight_background
            * weight_foreground
            * (mean_background - mean_foreground) ** 2
        )
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold

    return best_threshold


def preprocess(image):
    """把上传图片处理成 EMNIST 风格的 28×28 黑底白字图片。"""
    # 透明 PNG 先铺白底
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)

    # 手机照片可能带 EXIF 旋转信息，先摆正
    image = ImageOps.exif_transpose(image)

    # 自动灰度化
    gray = image.convert("L")

    # 背景是浅色就自动反色，变成黑底白字
    if _background_is_light(gray):
        gray = ImageOps.invert(gray)

    # 拉伸对比度，减少光照不均和阴影影响
    gray = ImageOps.autocontrast(gray, cutoff=1)

    # Otsu 自动二值化，但只拿它当掩码使用
    threshold = _otsu_threshold(gray)
    mask = gray.point(lambda pixel: 255 if pixel > threshold else 0)

    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError("没有检测到字符，请上传对比更明显的图片")

    # 裁灰度图，保留笔画边缘
    char = gray.crop(bbox)
    char_mask = mask.crop(bbox)
    char = Image.composite(
        char,
        Image.new("L", char.size, 0),
        char_mask,
    )

    # 等比例缩放，让字符长边为 20 像素
    width, height = char.size
    scale = 20.0 / max(width, height)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    char = char.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    # 放到 28×28 黑底画布中央
    canvas = Image.new("L", (28, 28), 0)
    left = (28 - new_width) // 2
    top = (28 - new_height) // 2
    canvas.paste(char, (left, top))

    # 调试：保存模型真正看到的 28×28 图片
    try:
        canvas.save(os.path.join(app.static_folder, "last_input.png"))
    except OSError:
        pass

    return canvas


def _make_views(canvas):
    """生成 5 个轻微变化的视图，做测试时增强。"""
    views = [canvas]

    for angle in (-8, 8):
        views.append(
            canvas.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                fillcolor=0,
            )
        )

    for dx in (-1, 1):
        shifted = Image.new("L", (28, 28), 0)
        shifted.paste(canvas, (dx, 0))
        views.append(shifted)

    return views


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    if file is None or not file.filename:
        return render_template("index.html", error="请选择一张图片")

    try:
        # 用 BytesIO 读取上传文件，兼容手机端上传
        image_bytes = file.read()
        if not image_bytes:
            return render_template("index.html", error="上传的文件为空")

        image = Image.open(BytesIO(image_bytes))
        image.load()

        canvas = preprocess(image)

        # 5 个视图一起送进模型
        views = _make_views(canvas)
        batch = torch.stack([transform(view) for view in views]).to(device)

        with torch.no_grad():
            outputs = model(batch)
            probabilities = F.softmax(outputs, dim=1)

            # 对 5 个视图的概率取平均
            mean_probabilities = probabilities.mean(dim=0, keepdim=True)
            confidence, predicted = torch.max(mean_probabilities, dim=1)

        raw_result = IDX_TO_CHAR[predicted.item()]

        # 后处理：强制数字纠错
        if FORCE_DIGIT_MAP:
            result = CONFUSION_MAP.get(raw_result, raw_result)
        else:
            result = raw_result

        return render_template(
            "index.html",
            result=result,
            confidence=round(confidence.item() * 100, 2),
        )

    except Exception as error:
        return render_template("index.html", error=f"图片处理失败：{error}")


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)