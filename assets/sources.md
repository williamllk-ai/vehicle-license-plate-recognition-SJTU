# 资源来源

- 检测与序列识别模型采用 [HyperLPR3](https://github.com/szad670401/HyperLPR)，Apache-2.0。使用官方 20230229 模型包中的 640 像素检测器与字符识别器，未重新训练网络。预处理和解码参考其 Python 实现。
- 车牌标注格式来自 [CCPD](https://github.com/detectRecog/CCPD)，MIT。样例通过 [1gubigu/ccpd](https://github.com/1gubigu/ccpd) 获取，保留原文件名和来源。去除重复图片后共 78 张，其中 5 张仅作字符库参考，73 张用于样例验证。
- 特殊颜色、双层及真实多车牌示例，以及 `platech.ttf` 字体来自 [Chinese_license_plate_detection_recognition](https://github.com/we0091234/Chinese_license_plate_detection_recognition)，其仓库使用 GPL-3.0。本项目随附相应许可证与源代码，按 GPL-3.0 分发。
- 字符库共 72 类、467 个模板，由上述字体与 5 张参考车牌生成。验证图不加入字符库。
- 桌面界面使用 PySide6，推理使用 ONNX Runtime CPU。软件依赖许可证随 exe 保留，详见 `licenses/`。

CCPD 文献：Xu Z., Yang W., Meng A., Lu N., Huang H. *Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline*. ECCV, 2018.
