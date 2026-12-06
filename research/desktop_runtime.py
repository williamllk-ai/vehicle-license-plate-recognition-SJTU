"""CPU-only runtime for the verified research desktop profiles."""
import sys
import numpy as np
from modules import ROOT, OriginalDetector, OriginalOCR, Pipeline
from plate_system import ROOT as ASSETS_ROOT, PlateSystem, plate_color, session
from refine_ocr import refine

MODELS = (ASSETS_ROOT / 'assets/models' if getattr(sys,'frozen',False)
          else ROOT/'desktop-dist/.build/models')


class DesktopOCR:
    def __init__(self, tuned=False):
        self.base = OriginalOCR()
        self.adapter = session(MODELS / 'research_adapter.onnx')
        self.tuned = session(MODELS / 'research_linear.onnx') if tuned else None

    def __call__(self, crop):
        tensor = self.base.input_tensor(crop)
        base = self.base.model.run(None, {'data': tensor})[0][0]
        blue = plate_color(crop) == '蓝色'
        if blue and self.tuned is not None:
            adapted = self.tuned.run(None, {'data': tensor})[0][0]
        else:
            scores = np.log(np.clip(base[None], 1e-7, 1.0))
            adapted = self.adapter.run(None, {'log_probabilities': scores})[0][0]
        return refine(base, adapted, blue, 'beam')


def profiles():
    return {
        '推荐 · 蓝牌增强': lambda: Pipeline(OriginalDetector(), DesktopOCR()),
        '对照 · 原版模型': PlateSystem,
        '实验 · 第二轮微调': lambda: Pipeline(OriginalDetector(), DesktopOCR(tuned=True)),
    }
