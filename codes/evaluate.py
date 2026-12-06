"""Evaluate original images against filename annotations, keeping negative images."""
from collections import defaultdict
import csv
import json
import platform
from pathlib import Path
import cv2
import numpy as np
from plate_system import ROOT, PlateSystem, annotate, export_results, read_image, write_image


def iou(a, b):
    a, b = np.array(a), np.array(b)
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(overlap))
    return intersection / max(float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection), 1e-8)


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def evaluate(system, manifest):
    records = []
    for row in manifest:
        if row['split'] != 'test':
            continue
        image = read_image(ROOT / row['file'])
        plates, timings = system.process(image)
        truth = row['plates']
        matched = set()
        truths = []
        for target in truth:
            choices = [(iou(target['box'], p.box), index) for index, p in enumerate(plates) if index not in matched]
            overlap, index = max(choices, default=(0, -1))
            detected = overlap >= .5
            if detected:
                matched.add(index)
            predicted = plates[index].record() if detected else None
            text = predicted['text'] if predicted else ''
            library_text = predicted['library_text'] if predicted else ''
            truths.append({'truth': target, 'matched_index': index if detected else None,
                           'iou': overlap, 'detected': detected, 'exact': text == target['text'],
                           'library_exact': library_text == target['text'],
                           'ocr_edits': edit_distance(text, target['text']),
                           'library_edits': edit_distance(library_text, target['text']),
                           'color_correct': bool(predicted and predicted['color'] == target['color'])})
        records.append({'file': row['file'], 'category': row['category'], 'shape': list(image.shape),
                        'plates': [p.record() for p in plates], 'truth_matches': truths,
                        'false_positive': len(plates) - len(matched), 'timings': timings,
                        'presence_correct': bool(plates) == bool(truth)})
        print(row['category'], len(records), flush=True)
    return records


def summarize(records):
    truths = [truth for row in records for truth in row['truth_matches']]
    negatives = [row for row in records if not row['truth_matches']]
    tp = sum(t['detected'] for t in truths)
    fp = sum(r['false_positive'] for r in records)
    n_chars = sum(len(t['truth']['text']) for t in truths)
    return {'images': len(records), 'positive_images': len(records) - len(negatives),
            'negative_images': len(negatives), 'ground_truth_plates': len(truths),
            'detected_plates': tp, 'false_positive_plates': fp,
            'detection_precision': tp / max(1, tp + fp), 'detection_recall': tp / max(1, len(truths)),
            'exact_plates': sum(t['exact'] for t in truths),
            'exact_accuracy': sum(t['exact'] for t in truths) / max(1, len(truths)),
            'library_exact_plates': sum(t['library_exact'] for t in truths),
            'ocr_character_error_rate': sum(t['ocr_edits'] for t in truths) / max(1, n_chars),
            'library_character_error_rate': sum(t['library_edits'] for t in truths) / max(1, n_chars),
            'character_count': n_chars,
            'color_correct': sum(t['color_correct'] for t in truths),
            'negative_correct': sum(not row['plates'] for row in negatives),
            'presence_correct': sum(row['presence_correct'] for row in records),
            'median_ms': float(np.median([r['timings']['total_ms'] for r in records])),
            'mean_ms': float(np.mean([r['timings']['total_ms'] for r in records]))}


def functional_checks(system):
    directory = ROOT / 'samples/functional'
    directory.mkdir(parents=True, exist_ok=True)
    write_image(directory / 'multi.png', read_image(ROOT / 'samples/special/single_blue.jpg'))
    (directory / 'corrupt.jpg').write_bytes(b'This is not an image.')
    (directory / 'unsupported.txt').write_text('not an image', 'utf-8')
    green = read_image(ROOT / 'samples/special/single_green.jpg')
    checks = []
    for width in (240, 640, 1920, 4096):
        resized = cv2.resize(green, (width, round(green.shape[0] * width / green.shape[1])))
        path = directory / f'size_{width}.png'
        write_image(path, resized)
        plates, timing = system.process(read_image(path))
        checks.append({'case': f'size_{width}', 'shape': list(resized.shape),
                       'plates': [p.record() for p in plates], 'timings': timing, 'handled': True})
    unicode_path = directory / '中文路径_样例.png'
    write_image(unicode_path, green)
    plates, _ = system.process(read_image(unicode_path))
    checks.append({'case': 'unicode_path', 'handled': len(plates) == 1,
                   'text': plates[0].text if plates else ''})
    for name in ('corrupt.jpg', 'unsupported.txt', 'missing.png'):
        try:
            read_image(directory / name)
        except ValueError as error:
            checks.append({'case': name, 'handled': True, 'message': str(error)})
        else:
            checks.append({'case': name, 'handled': False})
    write_image(directory / 'tiny.png', np.zeros((8, 8, 3), np.uint8))
    try:
        read_image(directory / 'tiny.png')
    except ValueError as error:
        checks.append({'case': 'tiny', 'handled': True, 'message': str(error)})
    return checks


def main():
    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    system = PlateSystem()
    # One warm-up excludes model initialization from per-image pipeline timing.
    system.process(read_image(next((ROOT / 'samples/ccpd/ccpd_base').glob('*.jpg'))))
    manifest = json.loads((ROOT / 'samples/manifest.json').read_text('utf-8'))
    records = evaluate(system, manifest)
    categories = defaultdict(list)
    for row in records:
        categories[row['category']].append(row)
    summary = summarize(records)
    summary['by_category'] = {name: summarize(rows) for name, rows in categories.items()}
    summary['runtime'] = {'python': platform.python_version(), 'opencv': cv2.__version__,
                          'processor': platform.processor(), 'inference_threads': 4,
                          'detector_size': 640, 'threshold': system.threshold, 'iou_threshold': .5}
    (results / 'evaluation.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), 'utf-8')
    (results / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), 'utf-8')
    special = []
    for path in sorted((ROOT / 'samples/special').glob('*')):
        image = read_image(path)
        plates, timings = system.process(image)
        export_results(results / 'examples' / path.stem, image, plates, timings)
        special.append({'file': path.relative_to(ROOT).as_posix(), 'plates': [p.record() for p in plates], 'timings': timings})
    (results / 'special_predictions.json').write_text(json.dumps(special, ensure_ascii=False, indent=2), 'utf-8')
    checks = functional_checks(system)
    (results / 'functional_checks.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2), 'utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
