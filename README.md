# 车牌识别系统

一个在本机离线运行的车牌识别系统。输入照片后，程序定位车牌、展开倾斜裁片并识别完整号码，同时展示颜色、字符分割和模板匹配结果。研究版可以在同一张图上切换模型，比较不同方案的输出。

如使用 Releases 中的 Windows 便携包，完整解压后双击 `车牌识别系统-研究版.exe`，保留旁边的 `_internal` 和许可证文件。便携版在 Windows x64 上使用 CPU 离线运行，无需另外安装 Python。

## 软件功能

- **打开和检查图片**：支持打开或拖入本地图像。一张图中有多张车牌时，可以点击结果行逐张查看定位框、号码、颜色和校正后的裁片。
- **查看识别过程**：界面展示二值图、逐字切分和字符库 Top-3 候选，便于分析模糊、粘连或裁切偏差。
- **比较方案**：研究版提供「推荐 · 蓝牌增强」「对照 · 原版模型」「实验 · 第二轮微调」。切换模式会重新处理当前图片。
- **导出结果**：可保存标注图、校正裁片、字符图和 JSON。研究版的 JSON 会记录识别模式。

## 方法

| 步骤 | 实现 |
|---|---|
| 定位与校正 | HyperLPR3 提供位置框和四个角点，使用 OpenCV 四点透视变换展开车牌。 |
| 号码识别 | HyperLPR3 序列 OCR 用 CTC 解码。第一轮训练冻结原识别网络，在时序输出上学习一个小型残差适配层。 |
| 普通蓝牌增强 | 颜色和初步识别符合条件时，额外搜索「省级简称 + 发牌机关字母 + 5 位序号」的候选。当候选分数不足时，保留普通解码结果。 |
| 颜色与字符展示 | 用 HSV 估计颜色，再通过二值化和投影切分字符。字符库采用 HOG 与像素特征做相似度匹配，主识别号码由序列 OCR 给出。 |

研究过程还比较了 YOLO26 四角检测、CNN+BiGRU、CNN+Transformer，以及第二轮直接微调分类头。固定第一轮适配层时，原检测器在 CCPD 留出集读对 **112/161**，替换为 YOLO26 后为 **81/161**。第二轮分类头提高了验证集成绩，但在外部复查低于蓝牌增强方案，因此桌面版默认保留原检测器和第一轮 OCR 适配层，并启用蓝牌格式解码。

## 实验效果

| 端到端识别方案 | 外部复查整牌正确 |
|---|---:|
| 原版 HyperLPR3 | 149/192（77.6%） |
| 原检测器 + 第一轮 OCR 适配层 | 155/192（80.7%） |
| **第一轮适配层 + 蓝牌格式解码（推荐）** | **160/192（83.3%）** |
| 第二轮线性分类头 | 159/192（82.8%） |

外部数据共 200 张，主牌定位按 IoU ≥ 0.5 统计，推荐方案命中 **198/200**。只有 192 张有完整号码，整牌正确要求定位命中且号码逐字一致。排除项目微调训练中出现过的号码后，推荐方案读对 **134/164**。这批图片已用于错例分析，成绩属于复查，不能视作一批全新的独立测试。

完整方法与结果分析见[实验报告 PDF](docs/experiment-report.pdf)。更多数据见[实验汇总](research/EXPERIMENTS.md)和[第二轮微调结果](research/results/finetune_round2/report.md)。

## 从源码运行

建议使用 Python 3.11。以下命令从仓库根目录启动原版桌面界面：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

原版也可用命令行处理单张图片：

```powershell
python app.py --cli "your-image.jpg" --output results/prediction
```

`codes/车牌识别实验.ipynb` 保留分步代码。公开版省略车牌原图和 Notebook 历史输出。研究版命令行、训练复现及 Windows 打包步骤见 [research/README.md](research/README.md)。

## 主要文件

- `app.py`：原版桌面和命令行入口。
- `codes/plate_system.py`：检测、校正、OCR、字符分割和匹配。
- `codes/gui.py`：PySide6 界面。研究版桌面入口为 `research/desktop_app.py`。
- `research/`：可替换模块、训练和评估脚本、实验权重、曲线与逐图结果。
- `assets/`：模型、字符库、字体、来源和许可证。
- `results/metrics.json`：初版汇总结果。研究版对照及脱敏记录见 `research/results/`。

## 来源与许可

模型、样本和字体的来源见 [assets/sources.md](assets/sources.md)。第三方资源的许可证位于 [assets/licenses/](assets/licenses/)，项目许可证见 [LICENSE](LICENSE)。

