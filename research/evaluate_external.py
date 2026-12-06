"""Evaluate a dataset with one labeled primary plate per image."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from app import build
from evaluate import edit_distance, iou
from modules import ROOT
from plate_system import ROOT as LEGACY, read_image


def pixel_id(image):
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).digest()


def check_data(dataset):
    rows = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8-sig'))
    with (dataset / 'ground_truth.csv').open(encoding='utf-8-sig', newline='') as stream:
        csv_rows = list(csv.DictReader(stream))
    by_file = {r['file']: r for r in csv_rows}
    expected = {r['file'] for r in rows}
    if (len(expected) != len(rows) or len(by_file) != len(csv_rows) or expected != set(by_file)
            or expected != {p.relative_to(dataset).as_posix() for p in (dataset/'images').glob('*.jpg')}):
        raise ValueError('Image, CSV and manifest file lists differ')
    identities = defaultdict(list)
    sources = defaultdict(int)
    legacy_manifest = json.loads((LEGACY/'samples/manifest.json').read_text('utf-8'))
    research = json.loads((ROOT/'data/manifest.json').read_text('utf-8'))
    research_text = {r['text'] for r in research if r['split'] == 'train'}
    for row in rows:
        path = dataset / row['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'File content differs from manifest: {row["file"]}')
        image = read_image(path)
        h,w = image.shape[:2]
        if len(row['plates']) != 1 or (w,h) != (row['width'],row['height']):
            raise ValueError(f'Image shape or target count differs: {row["file"]}')
        target, = row['plates']
        x1,y1,x2,y2 = target['box']
        corners = np.array(target['corners'], dtype=np.float32)
        if (not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h or corners.shape != (4,2)
                or not np.all((corners >= 0) & (corners < [w,h]))
                or not cv2.isContourConvex(corners) or cv2.contourArea(corners) <= 0):
            raise ValueError(f'Invalid coordinates: {row["file"]}')
        c = by_file[row['file']]
        if (bool(target['text']) != target['recognition_target']
                or c['recognition_target'] != str(int(target['recognition_target']))
                or (c['plate_text'] or None) != target['text']
                or c['plate_group'] != row['plate_group']
                or [int(c[k]) for k in ('x1','y1','x2','y2')] != target['box']):
            raise ValueError(f'CSV and JSON annotations differ: {row["file"]}')
        identities[pixel_id(image)].append(row['file'])
        sources[row['source']] += 1
    overlap = []
    prior = [(f'research:{r["split"]}',ROOT/r['image']) for r in research]
    prior.extend((f'legacy:{r["split"]}',LEGACY/r['file']) for r in legacy_manifest)
    prior.extend(('legacy:special',p) for p in (LEGACY/'samples/special').iterdir() if p.suffix.lower() in ('.jpg','.png'))
    for group,path in prior:
        for file in identities.get(pixel_id(read_image(path)), []):
            overlap.append(dict(file=file, prior_group=group, prior_file=path.name))
    return rows, dict(images=len(rows), recognition_targets=sum(r['plates'][0]['recognition_target'] for r in rows),
                      decoded_duplicates=[files for files in identities.values() if len(files)>1],
                      exact_image_overlap=overlap, sources=dict(sources),
                      training_text_overlap=sum(r['plates'][0]['text'] in research_text for r in rows),
                      training_text_overlap_files=[r['file'] for r in rows if r['plates'][0]['text'] in research_text])


def measure(rows, detector, ocr):
    valid = [r for r in rows if r['recognition_target']]
    detected = sum(r[f'{detector}_detected'] for r in rows)
    exact = sum(r[f'{ocr}_exact'] for r in valid)
    return dict(images=len(rows), detected=detected, recall=detected/len(rows),
                ocr_targets=len(valid), exact=exact, exact_rate=exact/len(valid) if valid else None,
                cer=sum(r[f'{ocr}_edits'] for r in valid)/sum(len(r['text']) for r in valid) if valid else None)


def unseen_plate_ocr(records, excluded):
    eligible = [r for r in records if r['recognition_target'] and r['file'] not in excluded]
    return {n:measure(eligible,n,n) for n in ('original','research')} if eligible else {}


def main(dataset, out):
    rows, checks = check_data(dataset)
    print({k: v for k,v in checks.items() if k != 'sources'}, flush=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    pairs = {'original': build('hyperlpr','hyperlpr'), 'research': build('hyperlpr','adapter')}
    records = []
    for row in rows:
        target, = row['plates']
        image = read_image(dataset / row['file'])
        valid = target['recognition_target']
        record = dict(file=row['file'], group=row['plate_group'], text=target['text'],
                      recognition_target=valid)
        for name, system in pairs.items():
            plates, _ = system.process(image)
            overlap, plate = max(((iou(target['box'], p.box),p) for p in plates),
                                 key=lambda pair: pair[0], default=(0.,None))
            hit = overlap >= .5
            prediction = plate.text if hit else ''
            record.update({f'{name}_detected':hit, f'{name}_iou':overlap, f'{name}_text':prediction,
                           f'{name}_exact':prediction == target['text'] if valid else None,
                           f'{name}_edits':edit_distance(target['text'],prediction) if valid else None})
        # Both deployed pipelines share this detector, but OCR affects their final filtering.
        raw = pairs['original'].detect(image)
        raw_iou = max((iou(target['box'], p[0]) for p in raw), default=0.)
        record.update(raw_iou=raw_iou, raw_detected=raw_iou >= .5)
        records.append(record)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    source_groups = {r['file']:r['source'] for r in rows}
    excludes = {r['file'] for r in checks['exact_image_overlap']}
    unique = set()
    for group in checks['decoded_duplicates']:
        unique.update(group[1:])
    clean = [r for r in records if r['file'] not in excludes | unique]
    counts = {name:measure(records,name,name) for name in pairs}
    summary = dict(checks=checks, raw_detected=sum(r['raw_detected'] for r in records),
                   overall=counts, nonoverlap={n:measure(clean,n,n) for n in pairs},
                   unseen_plate_ocr=unseen_plate_ocr(clean,set(checks['training_text_overlap_files'])),
                   by_group={g:{n:measure([r for r in records if r['group']==g],n,n) for n in pairs}
                             for g in sorted({r['group'] for r in records})},
                   by_source={s:{n:measure([r for r in records if source_groups[r['file']]==s],n,n) for n in pairs}
                              for s in sorted(set(source_groups.values()))})
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary['overall'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--out',type=Path, default=ROOT/'results/external_200')
    args = parser.parse_args()
    main(args.dataset.resolve(),args.out)
