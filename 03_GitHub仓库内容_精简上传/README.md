# 手写数字与字母识别系统

> 内蒙古大学电子信息工程学院 2026 秋季《深度学习》期末 AI 项目  
> 基于 PyTorch CNN + Flask 的真实场景手写字符识别

![项目演示](assets/demo.gif)

## 小组成员

| 姓名 | 学号 |
|---|---|
| 毛若一 | 0241121851 |
| 张言若 | 0241121845 |
| 张运柠 | 0241121863 |

## 项目简介

本项目实现了一个可以在电脑和手机上使用的手写字符识别 Web 系统，并进一步做成了游戏化的 **AI 手写街机**：系统给出一个字符，用户在网页画板上手写，AI 实时识别；答对加分、连击、倒计时、生命值、音效和本机排行榜一应俱全。原有的“照片识别”模式仍然保留。

项目重点解决两个问题：

1. **数字 / 字母互相干扰**：把 36 类任务拆成数字分支和字母分支，分别用 MNIST 与 EMNIST Letters 训练。
2. **手机照片与训练集分布不一致**：重写预处理，使用 HSV 饱和度 / 亮度联合提取笔迹，连通域筛选、字符裁剪和 28×28 归一化，并加入 5 视图 TTA。

## 效果

| 模型 / 测试 | 结果 |
|---|---|
| DigitNet · MNIST 测试集 | **99.16%** |
| LetterNet · EMNIST Letters 测试集 | **89.86%** |
| 9 张真实手写照片（单字符） | **8 / 9 正确** |

真实照片中，数字 5、6、8 和字母 A、E、H、N、X 均识别正确；`5 (2).jpg` 的字形更像 4 / Y，被模型识别为 1，属于样本本身的标注歧义。

## AI 手写街机

![手写街机](assets/game_demo.png)

- **三种模式**：数字关 0–9、字母关 A–Z、混合关（数字 + 字母）。
- **游戏机制**：60 秒倒计时、3 条生命、连击加成、答对撒花与音效、答错扣命。
- **AI 可视化**：右侧实时显示置信度和 Top-3 候选，让模型的“犹豫”变得可见。
- **原生实现**：HTML5 Canvas + Pointer Events 手写，Web Audio 合成音效，localStorage 保存本机排行榜，不依赖前端框架。
- **独立接口**：新增 `POST /api/predict` JSON 接口，街机与照片识别共用同一套模型和预处理。

![街机开始界面](assets/game_start.png)

## 项目结构

```text
.
├── README.md
├── index.html                     # GitHub Pages 项目主页（静态）
├── assets/                        # 项目主页图片与 Demo GIF
├── experiments/                   # 深度学习四次实验
│   ├── 实验01/
│   │   ├── 报告.pdf
│   │   ├── code/
│   │   └── results/
│   ├── 实验02/
│   ├── 实验03/
│   └── 实验04/
└── final-project/                 # 最终 AI 项目
    ├── app.py                     # Flask 后端
    ├── train_digit.py             # 数字模型训练
    ├── train_letter.py            # 字母模型基础训练
    ├── train_letter_mixed.py      # 混合字母模型训练
    ├── requirements.txt
    ├── templates/
    │   ├── game.html                # AI 手写街机
    │   └── index.html               # 照片识别
    ├── static/
    │   ├── game.css
    │   ├── game.js
    │   └── style.css
    ├── models/
    │   ├── digit_cnn.pth
    │   ├── letter_cnn.pth
    │   └── letter_cnn_mixed.pth
    ├── report/
    │   ├── 学习报告.docx
    │   ├── 学习报告.pdf
    │   ├── 代码.pdf
    │   └── 代码.tex
    ├── presentation/
    │   ├── 项目汇报.pptx
    │   └── 项目汇报.pdf
    └── demo/
        └── demo.gif
```

## 本地运行

环境建议：Python 3.10+，Windows / macOS / Linux 均可；没有 GPU 也能运行。

```bash
cd final-project
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

打开：

- 电脑：`http://127.0.0.1:5001`（默认进入 AI 手写街机）
- 照片识别：`http://127.0.0.1:5001/classic`
- 手机：确保手机和电脑在同一 Wi-Fi，访问 `http://<电脑局域网IP>:5001`

> 模型文件已经放在 `models/` 中，直接运行即可，不需要重新训练。  
> 如果要重新训练：`python train_digit.py`、`python train_letter.py` 或 `python train_letter_mixed.py`。

## 预处理流程

```text
手机照片
  → EXIF 摆正 / 灰度
  → HSV 饱和度 + 亮度提取笔迹
  → 形态学去噪
  → 连通域筛选、过滤贴边背景
  → 合并分离笔画
  → 裁剪字符、缩放到 20×20
  → 放到 28×28 黑底中央
  → ToTensor + Normalize
  → DigitNet / LetterNet
  → 5 视图 TTA
  → 字符 + 置信度
```

![预处理示例](assets/preprocess_example.png)

## 模型结构

| 层 | DigitNet | LetterNet |
|---|---|---|
| 输入 | 1×28×28 | 1×28×28 |
| 卷积 1 | 3×3，32 通道，BN，ReLU，2×2 池化 | 同左 |
| 卷积 2 | 3×3，64 通道，BN，ReLU，2×2 池化 | 同左 |
| 全连接 1 | 64×7×7 → 128，ReLU，Dropout 0.5 | 64×7×7 → 256，ReLU，Dropout 0.5 |
| 输出 | 128 → 10 | 256 → 26 |

## 相关材料

- 项目主页（GitHub Pages，静态展示）：<https://mao4815.github.io/handreading-recognition/>
- 学习报告：[final-project/report/学习报告.pdf](final-project/report/学习报告.pdf)
- 代码 PDF：[final-project/report/代码.pdf](final-project/report/代码.pdf)
- 答辩 PPT：[final-project/presentation/项目汇报.pdf](final-project/presentation/项目汇报.pdf)
- 四次实验：[experiments/](experiments/)

## 说明

GitHub Pages 只能托管静态 HTML/CSS/JS，不能运行 Flask 和 PyTorch。本仓库的 Pages 页面用于展示项目介绍、Demo GIF 和结果截图；**交互识别需要本地运行 Flask**。如果后续需要公网可交互演示，可以把 Flask 服务部署到 Render、Hugging Face Spaces 等支持 Python 的平台，或把模型导出为 ONNX 做纯前端推理。
