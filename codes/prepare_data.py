"""Build fixed annotations and a character library from fonts and five reference plates."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plate_system import ROOT, PROVINCES, ALPHANUM, SUFFIXES, FONT
from plate_system import read_image, rectify, segment_characters, normalize_char, char_feature

CCPD_PROVINCES = ['皖','沪','津','渝','冀','晋','蒙','辽','吉','黑','苏','浙','京','闽','赣','鲁','豫',
                  '鄂','湘','粤','桂','琼','川','贵','云','藏','陕','甘','青','宁','新']
CCPD_ALPHABETS = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
CCPD_ADS = CCPD_ALPHABETS + '0123456789'


def parse_ccpd(path):
    parts = path.stem.split('-')
    indices = [int(value) for value in parts[4].split('_')]
    text = CCPD_PROVINCES[indices[0]] + CCPD_ALPHABETS[indices[1]]
    text += ''.join(CCPD_ADS[index] for index in indices[2:])
    box = [int(value) for point in parts[2].split('_') for value in point.split('&')]
    points = np.array([[int(v) for v in point.split('&')] for point in parts[3].split('_')])
    # CCPD annotation order BR, BL, TL, TR.
    return {'text': text, 'color': '蓝色', 'box': box, 'corners': points[[2, 3, 0, 1]].tolist()}


def main():
    (ROOT / '.build').mkdir(exist_ok=True)
    rows, seen = [], set()
    for path in sorted((ROOT / 'samples/ccpd').rglob('*.jpg')):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        truth = [] if path.parent.name == 'ccpd_np' else [parse_ccpd(path)]
        rows.append({'file': path.relative_to(ROOT).as_posix(), 'category': path.parent.name,
                     'split': 'test', 'plates': truth, 'source': 'https://github.com/1gubigu/ccpd'})
    references = [row for row in rows if row['category'] == 'ccpd_base'][:5]
    for row in references:
        row['split'] = 'library'
    (ROOT / 'samples/manifest.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), 'utf-8')
    images, labels = [], []
    # Font templates cover all provinces and common plate characters.
    for character in PROVINCES + ALPHANUM + SUFFIXES:
        font = ImageFont.truetype(str(FONT), 70)
        glyph = Image.new('L', (100, 100))
        draw = ImageDraw.Draw(glyph)
        draw.text((50, 48), character, font=font, fill=255, anchor='mm', stroke_width=0)
        mask = np.asarray(glyph)
        for scale_x in (.85, 1., 1.15):
            resized = cv2.resize(mask, (round(100 * scale_x), 100))
            for thickness in (0, 1):
                variant = cv2.dilate(resized, np.ones((2, 2), np.uint8)) if thickness else resized
                images.append(normalize_char(variant))
                labels.append(character)
    # Ground-truth plate strings belong only to these five excluded reference images.
    for row in references:
        truth = row['plates'][0]
        crop = rectify(read_image(ROOT / row['file']), truth['corners'])
        _, characters = segment_characters(crop, truth['color'])
        for label, image in zip(truth['text'], characters):
            images.append(image)
            labels.append(label)
    features = np.stack([char_feature(image) for image in images])
    np.savez_compressed(ROOT / 'assets/character_library.npz', images=np.stack(images),
                        labels=np.array(labels), features=features)
    print('Samples', len(rows), 'library images', len(references), 'templates', len(images),
          'classes', len(set(labels)))
    # Contact sheet for independent manual annotation of special plate examples.
    paths = sorted((ROOT / 'samples/special').glob('*'))
    canvas = Image.new('RGB', (1400, 1000), 'white')
    draw = ImageDraw.Draw(canvas)
    for index, path in enumerate(paths):
        image = Image.open(path).convert('RGB')
        image.thumbnail((340, 440))
        x, y = (index % 4) * 350, (index // 4) * 500
        canvas.paste(image, (x, y + 30))
        draw.text((x + 5, y + 5), path.name, fill='black')
    canvas.save(ROOT / '.build/special_contact.jpg')


if __name__ == '__main__':
    main()
