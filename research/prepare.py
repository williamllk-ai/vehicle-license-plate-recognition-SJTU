"""Separate image/pose labels and oracle OCR crops with a shared grouped split."""
from pathlib import Path
import hashlib
import json
import shutil
import cv2
import numpy as np
from modules import ROOT, rectify
from prepare_data import parse_ccpd
from plate_system import ROOT as ORIGINAL


def main():
    records = json.loads((ROOT / 'data/source.json').read_text('utf-8'))
    seen = set()
    legacy = {p.stem for p in (ORIGINAL / 'samples/ccpd').rglob('*.jpg')}
    used = []
    for record in records:
        path = ROOT / 'data/images' / f"{record['index']}.jpg"
        src = Path(record['key'])
        if src.name in legacy:
            continue
        try:
            truth = parse_ccpd(src.with_suffix('.jpg'))
            # CCPD's official table places 藏 at index 25. The legacy helper
            # had a duplicate 鄂 in that slot.
            if src.name.split('-')[4].split('_')[0] == '25':
                truth['text'] = '藏' + truth['text'][1:]
        except (ValueError, IndexError):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        image = cv2.imread(str(path))
        if image is None or digest in seen:
            continue
        seen.add(digest)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = truth['box']
        points = np.array(truth['corners'], np.float32)
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and
                np.all(points >= 0) and np.all(points <= [w, h]) and
                cv2.contourArea(points) > 25):
            continue
        bucket = int(hashlib.sha256(truth['text'].encode()).hexdigest()[:8], 16) % 100
        split = 'train' if bucket < 75 else 'val' if bucket < 87 else 'test'
        pose_image = ROOT / 'data/detection/images' / split / path.name
        pose_label = ROOT / 'data/detection/labels' / split / path.with_suffix('.txt').name
        crop = ROOT / 'data/ocr' / split / path.name
        for file in (pose_image, pose_label, crop):
            file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, pose_image)
        row = [(x1 + x2) / (2*w), (y1 + y2) / (2*h), (x2-x1)/w, (y2-y1)/h]
        row.extend(v for x, y in points for v in (x/w, y/h, 2))
        pose_label.write_text('0 ' + ' '.join(f'{x:.8f}' for x in row) + '\n', 'utf-8')
        if not cv2.imwrite(str(crop), rectify(image, points)):
            raise OSError(crop)
        used.append(dict(**record, **truth, split=split, category=src.parent.name,
                         image=pose_image.relative_to(ROOT).as_posix(), crop=crop.relative_to(ROOT).as_posix()))
    (ROOT / 'data/manifest.json').write_text(json.dumps(used, ensure_ascii=False, indent=2), 'utf-8')
    pose = ROOT / 'data/detection'
    (pose / 'dataset.yaml').write_text(
        f'path: "{pose.as_posix()}"\ntrain: images/train\nval: images/val\ntest: images/test\n'
        'kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames: {0: plate}\n', 'utf-8')
    print({s: sum(r['split'] == s for r in used) for s in ('train', 'val', 'test')})


if __name__ == '__main__':
    main()
