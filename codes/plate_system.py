"""Offline plate detection, rectification, OCR and character-library retrieval.

Model preprocessing follows HyperLPR3 (Apache-2.0). All models are loaded
explicitly from assets, without package-import downloads or user-home writes.
"""
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
TOKENS = ["blank", "'", *'0123456789ABCDEFGHJKLMNOPQRSTUVWXYZ',
          *'云京冀吉学宁川挂新晋桂民沪津浙渝港湘琼甘皖粤航苏蒙藏警豫贵赣辽鄂闽陕青鲁黑领使澳']
PROVINCES = '京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新'
ALPHANUM = '0123456789ABCDEFGHJKLMNPQRSTUVWXYZ'
SUFFIXES = '学警港澳挂使领'
FONT = ROOT / 'assets/fonts/platech.ttf'
SUPPORTED = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def read_image(path):
    """Decode Unicode paths and apply EXIF orientation before returning BGR."""
    path = Path(path)
    if not path.is_file():
        raise ValueError('图片文件不存在，请重新选择。')
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError('不支持该文件类型，请选择 JPG、PNG、BMP、WEBP 或 TIFF 图片。')
    if path.stat().st_size > 100 * 1024 * 1024:
        raise ValueError('图片文件超过 100 MB，请先缩小后再打开。')
    try:
        with Image.open(path) as image:
            if image.width * image.height > 60_000_000:
                raise ValueError('图片超过 6000 万像素，请先缩小后再打开。')
            image = ImageOps.exif_transpose(image).convert('RGB')
            array = np.asarray(image)
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError('图片已损坏或无法解码，请选择其他图片。') from error
    if min(array.shape[:2]) < 16:
        raise ValueError('图片尺寸过小，宽和高至少需要 16 像素。')
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise OSError('图片编码失败。')
    encoded.tofile(path)


def session(path):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def rectify(image, corners):
    """Detector corners are ordered TL, TR, BR, BL."""
    points = np.asarray(corners, dtype=np.float32)
    width = max(np.linalg.norm(points[1] - points[0]), np.linalg.norm(points[2] - points[3]))
    height = max(np.linalg.norm(points[3] - points[0]), np.linalg.norm(points[2] - points[1]))
    width, height = max(16, round(width)), max(12, round(height))
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(points, target)
    return cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def plate_color(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    masks = {'蓝色': (h >= 95) & (h <= 140) & (s > 70) & (v > 45),
             '绿色': (h >= 35) & (h < 95) & (s > 45) & (v > 60),
             '黄色': (h >= 12) & (h < 35) & (s > 70) & (v > 70)}
    ratios = {name: float(mask.mean()) for name, mask in masks.items()}
    color = max(ratios, key=ratios.get)
    if ratios[color] >= .16:
        return color
    return '白色' if np.median(v) > 100 and np.median(s) < 65 else '黑色'


def binary_plate(crop, color):
    image = cv2.resize(crop, (440, 120))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    mode = cv2.THRESH_BINARY if color in ('蓝色', '黑色') else cv2.THRESH_BINARY_INV
    mask = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)[1]
    # Remove frame/rivets near the border, retaining inner character strokes.
    mask[:12] = 0
    mask[108:] = 0
    mask[:, :9] = 0
    mask[:, 431:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area < 18 or height > 105 or width > 100:
            mask[labels == label] = 0
    return mask


def normalize_char(mask):
    ys, xs = np.nonzero(mask)
    canvas = np.zeros((48, 32), np.uint8)
    if len(xs) == 0:
        return canvas
    glyph = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = min(28 / glyph.shape[1], 42 / glyph.shape[0])
    width, height = max(1, round(glyph.shape[1] * scale)), max(1, round(glyph.shape[0] * scale))
    glyph = cv2.resize(glyph, (width, height), interpolation=cv2.INTER_AREA)
    x, y = (32 - width) // 2, (48 - height) // 2
    canvas[y:y + height, x:x + width] = glyph
    return canvas


def segment_characters(crop, color, double=False):
    """Projection valleys around plate-layout positions, independent of OCR text.

    Seven/eight slots follow the plate color. Double-line plates are split into
    two top and five bottom slots. Boundaries snap to local projection minima.
    """
    if double:
        height = crop.shape[0]
        top = crop[:max(1, int(height * .42))]
        bottom = crop[int(height * .40):]
        upper = _segment_row(binary_plate(top, color), 2, regular=False)
        lower_mask = binary_plate(bottom, color)
        lower = _segment_row(lower_mask, 5, regular=False)
        mask = np.vstack((binary_plate(top, color), lower_mask))
        return mask, upper + lower
    mask = binary_plate(crop, color)
    count = 8 if color == '绿色' else 7
    return mask, _segment_row(mask, count, regular=True)


def _segment_row(mask, count, regular):
    height, width = mask.shape
    projection = (mask > 0).sum(axis=0).astype(float)
    # Mainland single-line plate has a wider separator after the second glyph.
    centers = np.linspace(.09, .92, count) * width
    if regular and count == 7:
        centers = np.array([.095, .225, .405, .525, .645, .765, .885]) * width
    edges = [int(max(8, centers[0] - width / count / 2))]
    for center in (centers[:-1] + centers[1:]) / 2:
        left, right = int(center - width * .025), int(center + width * .025)
        costs = projection[left:right] + .015 * np.abs(np.arange(left, right) - center)
        edges.append(left + int(np.argmin(costs)))
    edges.append(int(min(width - 8, centers[-1] + width / count / 2)))
    return [normalize_char(mask[:, left:right]) for left, right in zip(edges, edges[1:])]


HOG = cv2.HOGDescriptor((32, 48), (16, 16), (8, 8), (8, 8), 9)


def char_feature(mask):
    hog = HOG.compute(mask).ravel()
    pixels = cv2.resize(mask, (8, 12)).astype(np.float32).ravel() / 255
    feature = np.concatenate((hog, .35 * pixels))
    return feature / max(float(np.linalg.norm(feature)), 1e-8)


class CharacterLibrary:
    """Font exemplars plus separate real-image exemplars, nearest cosine match."""
    def __init__(self, path=None):
        path = path or ROOT / 'assets/character_library.npz'
        data = np.load(path, allow_pickle=False)
        self.features = data['features']
        self.labels = data['labels']
        self.images = data['images']

    def match(self, characters):
        matches = []
        for index, character in enumerate(characters):
            allowed = PROVINCES if index == 0 else ALPHANUM + SUFFIXES
            if index == 1:
                allowed = ALPHANUM[10:]
            scores = self.features @ char_feature(character)
            scores[~np.isin(self.labels, list(allowed))] = -np.inf
            order = np.argsort(scores)[::-1]
            candidates, used = [], set()
            for item in order:
                label = str(self.labels[item])
                if label not in used and np.isfinite(scores[item]):
                    candidates.append({'char': label, 'similarity': float(scores[item]), 'template': int(item)})
                    used.add(label)
                if len(candidates) == 3:
                    break
            matches.append(candidates)
        return matches


@dataclass
class Plate:
    box: list
    corners: list
    detection_score: float
    text: str
    confidence: float
    color: str
    double: bool
    crop: np.ndarray = field(repr=False)
    binary: np.ndarray = field(repr=False)
    characters: list = field(repr=False)
    matches: list = field(repr=False)

    def record(self):
        return dict(box=self.box, corners=self.corners, detection_score=self.detection_score,
                    text=self.text, confidence=self.confidence, color=self.color,
                    character_count=len(self.text), segmentation_count=len(self.characters),
                    double_line=self.double, library_text=''.join(m[0]['char'] for m in self.matches),
                    character_matches=self.matches)


class PlateSystem:
    def __init__(self, detection_size=640, threshold=.35, library=True):
        self.detection_size = detection_size
        self.threshold = threshold
        models = ROOT / 'assets/models'
        self.detector = session(models / f'y5fu_{detection_size}x_sim.onnx')
        self.recognizer = session(models / 'rpv3_mdict_160_r3.onnx')
        self.library = CharacterLibrary() if library else None

    def detect(self, image):
        height, width = image.shape[:2]
        size = self.detection_size
        ratio = min(size / height, size / width)
        resized = cv2.resize(image, (max(1, int(width * ratio)), max(1, int(height * ratio))))
        left, top = (size - resized.shape[1]) // 2, (size - resized.shape[0]) // 2
        padded = np.zeros((size, size, 3), np.uint8)
        padded[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        output = self.detector.run(None, {'input': tensor})[0][0]
        output = output[output[:, 4] >= self.threshold]
        if len(output) == 0:
            return []
        scores = output[:, 4] * output[:, 13:15].max(axis=1)
        output = output[scores >= self.threshold]
        scores = scores[scores >= self.threshold]
        boxes = np.column_stack((output[:, :2] - output[:, 2:4] / 2, output[:, 2:4]))
        kept = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.threshold, .45)
        detections = []
        for index in np.asarray(kept).ravel():
            row = output[index]
            x, y, w, h = boxes[index]
            box = [(x - left) / ratio, (y - top) / ratio,
                   (x + w - left) / ratio, (y + h - top) / ratio]
            box = np.clip(box, [0, 0, 0, 0], [width, height, width, height]).tolist()
            corners = (row[5:13].reshape(4, 2) - [left, top]) / ratio
            if box[2] - box[0] > 3 and box[3] - box[1] > 3:
                detections.append((box, corners.tolist(), float(scores[index]), bool(row[14] > row[13])))
        return sorted(detections, key=lambda item: (item[0][1], item[0][0]))

    def recognize(self, crop):
        height, width = crop.shape[:2]
        resized_width = min(160, max(48, math.ceil(48 * width / height)))
        resized = cv2.resize(crop, (resized_width, 48)).astype(np.float32)
        tensor = np.zeros((1, 3, 48, 160), np.float32)
        tensor[0, :, :, :resized_width] = (resized.transpose(2, 0, 1) - 127.5) / 127.5
        probabilities = self.recognizer.run(None, {'data': tensor})[0][0]
        indices = probabilities.argmax(axis=1)
        keep = (indices != 0) & np.r_[True, indices[1:] != indices[:-1]]
        text = ''.join(TOKENS[index] if index < len(TOKENS) else '?' for index in indices[keep])
        confidence = float(probabilities.max(axis=1)[keep].mean()) if keep.any() else 0.
        return text, confidence

    def process(self, image):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError('输入必须为非空的三通道图片。')
        start = time.perf_counter()
        detections = self.detect(image)
        detection_ms = (time.perf_counter() - start) * 1000
        plates = []
        for box, corners, score, double in detections:
            crop = rectify(image, corners)
            if double:
                height = crop.shape[0]
                top, bottom = crop[:int(height * .4)], crop[int(height * .4):]
                upper_text, upper_conf = self.recognize(top)
                lower_text, lower_conf = self.recognize(bottom)
                text, confidence = upper_text + lower_text, (upper_conf + lower_conf) / 2
            else:
                text, confidence = self.recognize(crop)
            # A plate candidate needs a readable sequence. Empty/fragmented OCR
            # commonly comes from bumper frames and printed advertisements.
            # Keep unusual readable plates visible, including unsupported formats.
            if (len(text) < 5 or confidence < .45) and score < .8:
                continue
            color = plate_color(crop)
            binary, characters = segment_characters(crop, color, double)
            matches = self.library.match(characters) if self.library else []
            plates.append(Plate(box, corners, score, text, confidence, color, double,
                                crop, binary, characters, matches))
        return plates, {'detection_ms': detection_ms, 'total_ms': (time.perf_counter() - start) * 1000}


def annotate(image, plates):
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    font_size = max(16, round(max(width, height) / 65))
    font = ImageFont.truetype(str(FONT), font_size)
    line_width = max(2, round(max(width, height) / 500))
    for index, plate in enumerate(plates, 1):
        points = [tuple(point) for point in plate.corners]
        draw.line(points + points[:1], fill='#13aaa0', width=line_width)
        x, y = plate.box[:2]
        label = f'{index}  {plate.text or "未读出"}  {plate.color}'
        bounds = draw.textbbox((0, 0), label, font=font)
        text_width = bounds[2] - bounds[0] + 12
        x = max(0, min(x, width - text_width))
        y = max(0, y - font_size - 12)
        draw.rectangle((x, y, x + text_width, y + font_size + 9), fill='#153850')
        draw.text((x + 6, y + 1), label, font=font, fill='white')
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def export_results(directory, image, plates, timings):
    """Write one complete run to a new caller-chosen directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_image(directory / 'annotated.png', annotate(image, plates))
    for index, plate in enumerate(plates, 1):
        write_image(directory / f'plate_{index:02}.png', plate.crop)
        write_image(directory / f'binary_{index:02}.png', plate.binary)
        for char_index, character in enumerate(plate.characters, 1):
            write_image(directory / f'plate_{index:02}_char_{char_index:02}.png', character)
    payload = {'plate_count': len(plates), 'timings': timings, 'plates': [p.record() for p in plates]}
    (directory / 'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), 'utf-8')
