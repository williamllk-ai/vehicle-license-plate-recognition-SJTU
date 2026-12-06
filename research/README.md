# 车牌识别系统 · 本地研究版

本目录位于仓库的 `research/`，复用仓库根目录里的基础模型、字符库和校正代码。下载并重建数据后可复现训练；运行发布的权重不需要下载训练集。汇总见 [全部实验](EXPERIMENTS.md)。

## 运行

Windows 便携版发布在仓库的 Releases 页面。完整解压后双击 `车牌识别系统-研究版.exe`，保留同目录的 `_internal` 和许可证文件。

从本目录执行。建议 Python 3.11，GPU 训练需安装匹配 CUDA 的 PyTorch 和 TorchVision。

~~~powershell
python -m pip install -r requirements.txt
python app.py "your-image.jpg" --ocr adapter_beam
python app.py data/detection/images/test/1105.jpg --detector yolo26 --ocr adapter
~~~

默认组合见 `results/selected.json`。可单独指定 `--detector hyperlpr|yolo26` 和 `--ocr hyperlpr|adapter|multiview|bigru|transformer`。YOLO26 试验权重只使用单层车牌标签；双层和特殊牌型建议使用原系统并单独验证。

`bigru_syn` 和 `transformer_syn` 使用合成裁片预训练，再用真实裁片微调。

错例复查新增 `--ocr adapter_beam` 选项。在现有适配层之后，对符合条件的普通蓝牌使用七位格式的 CTC 解码。示例和复查结果见 [错例分析](results/ocr_error_study/README.md)。

第二轮微调对比原分类层、时序卷积头和原适配层的继续训练。用 `--ocr tuned` 运行验证集选出的组合。结果和图表见 [微调实验报告](results/finetune_round2/report.md)。复现顺序为 `python finetune_data.py`、`python finetune_round2.py`、`python evaluate_round2.py ../plate-test-200-with-ground-truth`、`python report_round2.py`。

## 资料位置

| 位置 | 内容 |
|---|---|
| `modules.py`、`ocr.py` | 检测和序列识别适配器、OCR 输出层及两种序列结构 |
| `data/manifest.json` | 样本来源、框、四角、车牌号和划分 |
| `data/detection/` | 原图和 YOLO Pose 标签 |
| `data/ocr/` | 标注四角裁出的 OCR 图像 |
| `runs/detection/yolo26_pose/` | YOLO26 训练设置、验证曲线、权重 |
| `runs/ocr/` | 每种 OCR 的训练记录和验证集最优权重 |
| `results/val/`、`results/test/` | `detection`、`ocr`、`pipeline` 三套分开的逐图 CSV 及汇总 |
| `EXPERIMENTS.md`、`results/finetune_round2/` | 实验汇总、第二轮比较图和训练曲线 |

训练和评测用的是 CCPD2019 镜像的确定性子样本，远近和困难各 600 张。原 HyperLPR3 训练数据与这些样本的重叠情况未知。YOLO26n-Pose 权重来自 Ultralytics，原始资料来源见 [CCPD](https://github.com/detectRecog/CCPD)、[数据镜像](https://huggingface.co/datasets/JorgeLlorente/CCPD-Dataset) 和 [YOLO Pose 文档](https://docs.ultralytics.com/tasks/pose/)。

## 复现

个人资料、车牌图、原始号码和中间缓存均不随公开版本分发。要在本地重建训练输入，可运行 `python download_data.py` 与 `python prepare.py`。YOLO26 初始化权重位于 `weights/`。完整外部复查还需要另外提供带真值的图片及历史数据目录。以下命令在研究目录执行。

~~~powershell
python train_detection.py --epochs 12
python train_ocr.py adapter --epochs 24
python train_ocr.py bigru --epochs 55
python train_ocr.py transformer --epochs 55
python synthetic.py
python train_ocr.py transformer --epochs 35 --synthetic-epochs 20
python train_ocr.py bigru --epochs 35 --synthetic-epochs 20
python evaluate_research.py val
python select_model.py
python evaluate_research.py test
~~~

训练会覆盖同名实验的输出。选择组合只读取验证集；报告从保留集逐图结果生成，不根据测试结果回选模型。

## 构建 Windows 研究版

以下路径从本目录计算。先在研究环境中安装本目录的依赖，执行 `python export_desktop_models.py desktop-dist/.build/models`，把已保存的两组权重转换成 ONNX。再在单独的 Windows Python 3.11 环境中安装仓库根目录的 `requirements.txt`，运行 `python build_desktop.py`。源代码启动用 `python desktop_app.py`，便携输出位于 `desktop-dist/portable/`。

桌面版默认使用 `adapter_beam`。原版和第二轮线性头用于界面对照。便携推理随包提供模型与 CPU 运行依赖，无需下载训练集。
