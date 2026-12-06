"""Interchangeable detection and OCR adapters for the original GUI pipeline."""
from pathlib import Path
import math
import sys
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent
LEGACY_ROOT = (ROOT.parent if (ROOT.parent / 'codes/plate_system.py').is_file()
               else ROOT.parent / 'final-project-plate-recognition')
sys.path.insert(0, str(LEGACY_ROOT / 'codes'))
from plate_system import PlateSystem, CharacterLibrary, TOKENS, rectify, session


class OriginalOCR:
    def __init__(self):
        from plate_system import ROOT as ORIGINAL
        self.model = session(ORIGINAL / 'assets/models/rpv3_mdict_160_r3.onnx')

    @staticmethod
    def input_tensor(crop):
        h, w = crop.shape[:2]
        width = min(160, max(48, math.ceil(48 * w / h)))
        resized = cv2.resize(crop, (width, 48)).astype(np.float32)
        tensor = np.zeros((1, 3, 48, 160), np.float32)
        tensor[0, :, :, :width] = (resized.transpose(2, 0, 1) - 127.5) / 127.5
        return tensor

    def scores(self, crop):
        return self.model.run(None, {'data': self.input_tensor(crop)})[0][0]

    def __call__(self, crop):
        return decode(self.scores(crop))


class PhotometricOCR:
    """Average aligned CTC scores under conservative contrast and sharpening views."""
    def __init__(self, base):
        self.base = base

    def __call__(self, crop):
        smooth = cv2.GaussianBlur(crop, (3, 3), .8)
        sharp = cv2.addWeighted(crop, 1.5, smooth, -.5, 0)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(4, 2)).apply(lab[:, :, 0])
        contrast = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        p = (.60 * self.base.scores(crop) + .20 * self.base.scores(sharp)
             + .20 * self.base.scores(contrast))
        return decode(p)


def decode(probs):
    indices = probs.argmax(axis=-1)
    keep = (indices != 0) & np.r_[True, indices[1:] != indices[:-1]]
    return (''.join(TOKENS[i] if i < len(TOKENS) else '?' for i in indices[keep]),
            float(probs.max(-1)[keep].mean()) if keep.any() else 0.)


class OriginalDetector:
    def __init__(self, threshold=.35):
        from plate_system import ROOT as ORIGINAL
        self.detection_size = 640
        self.threshold = threshold
        self.detector = session(ORIGINAL / 'assets/models/y5fu_640x_sim.onnx')

    def __call__(self, image):
        return PlateSystem.detect(self, image)


class YoloPoseDetector:
    def __init__(self, weights, threshold=.35, device='cpu'):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.threshold = threshold
        self.device = device

    def __call__(self, image):
        result = self.model.predict(image, imgsz=480, conf=self.threshold, iou=.45,
                                    device=self.device, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        points = result.keypoints.xy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        detections = []
        for box, corners, score in zip(boxes, points, scores):
            if min(box[2:] - box[:2]) <= 3:
                continue
            if cv2.contourArea(corners.astype(np.float32)) < 16:
                x1, y1, x2, y2 = box
                corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            detections.append((box.tolist(), corners.tolist(), float(score), False))
        return detections


class Pipeline(PlateSystem):
    """Reuse legacy crop, layout and output behavior with injectable stage adapters."""
    def __init__(self, detector, recognizer, library=True):
        self.detect = detector
        self.recognize = recognizer
        self.library = CharacterLibrary() if library else None
