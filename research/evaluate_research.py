"""Evaluate detector, OCR on oracle crops, and combinations independently."""
import argparse
import csv
import json
import os
import platform
from collections import defaultdict
from itertools import product
from time import perf_counter
import cv2
import numpy as np
import torch
from modules import ROOT, OriginalDetector, OriginalOCR, PhotometricOCR, YoloPoseDetector, Pipeline
from ocr import TorchOCR
from evaluate import iou, edit_distance
from plate_system import ROOT as ORIGINAL, read_image


def timed(call, x):
    start = perf_counter()
    result = call(x)
    return result, (perf_counter() - start) * 1000


def experiment(stage, name, rows, model, split):
    output = []
    for row in rows:
        target = row.get('text', '')
        image = read_image(row['path'])
        prediction, elapsed = timed(model, image)
        record = dict(name=name, index=row['index'], category=row['category'],
                      target=target, ms=elapsed)
        if stage == 'ocr':
            record.update(text=prediction[0], edits=edit_distance(target, prediction[0]),
                          chars=len(target), exact=int(prediction[0] == target))
        else:
            if stage == 'pipeline':
                prediction = [(p.box, p.corners, p.text) for p in prediction[0]]
            candidates = [(iou(row['box'], p[0]), p) for p in prediction] if target else []
            overlap, matched = max(candidates, key=lambda a: a[0], default=(0., None))
            hit = int(overlap >= .5)
            corners = (float(np.linalg.norm(np.asarray(matched[1])-row['corners'], axis=1).mean()
                             / np.linalg.norm(np.subtract(row['box'][2:], row['box'][:2])))
                       if hit else None)
            record.update(positive=int(bool(target)), hit=hit, iou=overlap, corner_error=corners,
                          false_positive=len(prediction) - hit)
            if stage == 'pipeline':
                text = matched[2] if hit else ''
                record.update(text=text, exact=int(bool(hit) and text == target),
                              edits=edit_distance(target, text) if target else 0, chars=len(target))
        output.append(record)
    folder = ROOT / 'results' / split / stage
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    groups = defaultdict(list)
    for row in output:
        groups[row['category']].append(row)
    prefixes = defaultdict(list)
    for row in output:
        if row['target']:
            prefixes['wan_A' if row['target'].startswith('皖A') else 'other'].append(row)
    return dict(overall=summary(output), categories={k: summary(v) for k,v in groups.items()},
                prefixes={k: summary(v) for k,v in prefixes.items()})


def summary(rows):
    positives = sum(r.get('positive', 1) for r in rows)
    info = dict(images=len(rows), positives=positives, median_ms=float(np.median([r['ms'] for r in rows])))
    if 'hit' in rows[0]:
        tp = sum(r['hit'] for r in rows)
        fp = sum(r['false_positive'] for r in rows)
        corners = [r['corner_error'] for r in rows if r['corner_error'] is not None]
        info.update(tp=tp, fp=fp, recall=tp/positives if positives else None,
                    precision=tp/(tp+fp) if tp+fp else None,
                    corner_error=float(np.mean(corners)) if corners else None)
    if 'exact' in rows[0]:
        exact = sum(r['exact'] for r in rows)
        chars = sum(r['chars'] for r in rows)
        info.update(exact=exact, exact_rate=exact/positives if positives else None,
                    cer=sum(r['edits'] for r in rows)/chars if chars else None)
    return info


def run(split):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    manifest = json.loads((ROOT / 'data/manifest.json').read_text('utf-8'))
    rows = [r for r in manifest if r['split'] == split]
    weights = ROOT / 'runs/detection/yolo26_pose/weights/best.pt'
    detectors = {'hyperlpr': OriginalDetector(), 'yolo26': YoloPoseDetector(weights)}
    original = OriginalOCR()
    recognizers = {'hyperlpr': original, 'multiview': PhotometricOCR(original)}
    for kind in ('adapter', 'bigru', 'transformer', 'bigru_syn', 'transformer_syn'):
        path = ROOT / 'runs/ocr' / kind / 'best.pt'
        recognizers[kind] = TorchOCR(path)
    images = [dict(r, path=ROOT/r['image']) for r in rows]
    crops = [dict(r, path=ROOT/r['crop']) for r in rows]
    if split == 'test':
        images.extend(dict(index='neg_'+p.stem, category='legacy_negative', path=p)
                      for p in sorted((ORIGINAL/'samples/ccpd/ccpd_np').glob('*.jpg')))
    report = dict(detection={}, ocr={}, pipeline={})
    for stage, sample, models in (
        ('detection', images, detectors), ('ocr', crops, recognizers),
        ('pipeline', images, {f'{d}-{r}': Pipeline(detectors[d], recognizers[r])
                              for d,r in product(detectors, recognizers)})):
        for name, model in models.items():
            call = model.process if stage == 'pipeline' else model
            first = read_image(sample[0]['path'])
            for _ in range(3):
                call(first)
            report[stage][name] = experiment(stage, name, sample, call, split)
            print(split, stage, name, report[stage][name]['overall'], flush=True)
        combined = [dict(model=name, **m['overall']) for name,m in report[stage].items()]
        with (ROOT/'results'/split/stage/'comparison.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
            writer.writeheader()
            writer.writerows(combined)
    (ROOT/'results'/split/'summary.json').write_text(json.dumps(report, indent=2), 'utf-8')
    runtime = dict(python=platform.python_version(), torch=str(torch.__version__),
                   opencv=cv2.__version__, processor=platform.processor(),
                   device='cpu', torch_threads=torch.get_num_threads(),
                   onnx_threads=4, warmup_images=3)
    (ROOT/'results'/split/'runtime.json').write_text(json.dumps(runtime, indent=2), 'utf-8')


if __name__ == '__main__':
    (ROOT / '.yolo').mkdir(exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['val','test'])
    run(parser.parse_args().split)
