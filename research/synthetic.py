"""Generate balanced synthetic single-row crops as OCR pretraining only."""
from pathlib import Path
import json
import random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from modules import ROOT
from plate_system import FONT, PROVINCES, ALPHANUM


def generate(count=8000):
    rng = random.Random(1024)
    noise = np.random.default_rng(1024)
    manifest = json.loads((ROOT/'data/manifest.json').read_text('utf-8'))
    occupied = {r['text'] for r in manifest}
    font = ImageFont.truetype(str(FONT), 31)
    folder = ROOT/'data/ocr/synthetic'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(count):
        while True:
            text = (rng.choice(PROVINCES) + rng.choice(ALPHANUM[10:])
                    + ''.join(rng.choices(ALPHANUM, k=5)))
            if text not in occupied:
                occupied.add(text)
                break
        rgb = (rng.randint(8,48), rng.randint(35,100), rng.randint(100,220))
        canvas = Image.new('RGB', (160,48), rgb)
        draw = ImageDraw.Draw(canvas)
        start, step = rng.uniform(8,13), rng.uniform(19,21)
        for j, character in enumerate(text):
            light = rng.randint(190,255)
            draw.text((start+j*step+(4 if j>1 else 0), 24+rng.uniform(-2,2)), character,
                      font=font, fill=(light,light,light), anchor='mm')
        image = np.asarray(canvas)[:,:,::-1].copy()
        matrix = cv2.getRotationMatrix2D((80,24), rng.uniform(-4,4), rng.uniform(.91,1.04))
        image = cv2.warpAffine(image, matrix, (160,48), borderMode=cv2.BORDER_REPLICATE)
        w = rng.randint(55,160)
        image = cv2.resize(cv2.resize(image,(w, round(48*w/160)), interpolation=cv2.INTER_AREA), (160,48))
        image = np.clip(image.astype(np.float32)+noise.normal(0,rng.uniform(0,10),image.shape),
                        0,255).astype(np.uint8)
        path = folder/f'{i:05d}.jpg'
        if not cv2.imwrite(str(path),image):
            raise OSError(path)
        rows.append(dict(crop=path.relative_to(ROOT).as_posix(),text=text))
    (folder/'manifest.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), 'utf-8')


if __name__ == '__main__':
    generate()
