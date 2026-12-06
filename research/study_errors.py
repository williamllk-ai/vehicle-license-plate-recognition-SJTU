"""Choose an OCR variant on CCPD val, then revisit all external images."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import cv2
import torch
from app import build
from evaluate import edit_distance, iou
from modules import ROOT, Pipeline, rectify, decode
from plate_system import read_image, plate_color
from refine_ocr import OPTIONS, refine


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def run(images, adapter, detector):
    # Each crop is scored once. All candidates get the same two score matrices.
    candidate = ('adapter', *OPTIONS)
    output = []
    for path, row in images:
        image = read_image(path)
        truth, = row['plates']
        text = truth['text']
        cache = {}
        detections = detector(image)

        def score(crop, option):
            key = crop.shape, crop.tobytes()
            if key not in cache:
                original = adapter.original.scores(crop)
                cache[key] = original, adapter.scores(crop, original), plate_color(crop) == '蓝色'
            base, adapted, blue = cache[key]
            return refine(base,adapted,blue,option) if option else decode(adapted)

        item = dict(file=row['file'], group=row['plate_group'], target=text,
                    raw_iou=max((iou(truth['box'],p[0]) for p in detections),default=0.))
        for name in candidate:
            system = Pipeline(lambda _: detections, lambda crop: score(crop,None if name=='adapter' else name),
                              library=False)
            plates, _ = system.process(image)
            overlap,p = max(((iou(truth['box'],p.box),p) for p in plates),
                            key=lambda pair:pair[0],default=(0.,None))
            item[name] = p.text if overlap >= .5 else ''
            item[name+'_hit'] = overlap >= .5
            item[name+'_extra'] = len(plates) - int(overlap >= .5)
        if row.get('diagnose') and text and item['adapter'] != text:
            crop = rectify(image,truth['corners'])
            item['oracle_single'] = score(crop,None)[0]
            split = int(crop.shape[0]*.4)
            item['oracle_double'] = score(crop[:split],None)[0] + score(crop[split:],None)[0]
            item['truth_crop_size'] = f'{crop.shape[1]}x{crop.shape[0]}'
        output.append(item)
    return output


def summary(records, variant):
    available = [r for r in records if r['target']]
    return dict(images=len(records), hits=sum(r[variant+'_hit'] for r in records),
                extra_outputs=sum(r[variant+'_extra'] for r in records),
                ocr_targets=len(available), exact=sum(r['target']==r[variant] for r in available),
                edits=sum(edit_distance(r['target'],r[variant]) for r in available))


def csv_save(path, rows):
    with path.open('w', encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def ccpd_rows(manifest, split):
    return [(ROOT/r['image'],dict(file=r['image'],plate_group='ccpd',plates=[r]))
            for r in manifest if r['split']==split]


def main(dataset, recheck_ccpd=False):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    system = build('hyperlpr','adapter')
    folder = ROOT/'results/ocr_error_study'
    folder.mkdir(parents=True,exist_ok=True)
    manifest = read(ROOT/'data/manifest.json')
    if recheck_ccpd:
        rows = run(ccpd_rows(manifest,'test'),system.recognize,system.detect)
        result = {n:summary(rows,n) for n in ('adapter',*OPTIONS)}
        csv_save(folder/'ccpd_test_recheck.csv',rows)
        (folder/'ccpd_test_recheck.json').write_text(json.dumps(result,indent=2),'utf-8')
        print(result)
        return
    val = ccpd_rows(manifest,'val')
    candidates = ('adapter',*OPTIONS)
    val_rows = run(val,system.recognize,system.detect)
    metrics = {n:summary(val_rows,n) for n in candidates}
    # Strictly higher exact accuracy is required before replacing the previous default.
    chosen = max(candidates,key=lambda n:(metrics[n]['exact'],n=='adapter',
                                          -metrics[n]['extra_outputs'],-metrics[n]['edits']))
    (folder/'validation_selection.json').write_text(json.dumps(dict(selected=chosen,metrics=metrics),
                                                              indent=2),'utf-8')
    csv_save(folder/'validation.csv',val_rows)
    print('validation',chosen,metrics,flush=True)
    ext = read(dataset/'manifest.json')
    rows = run([(dataset/r['file'],dict(r,diagnose=True)) for r in ext],system.recognize,system.detect)
    train_text = {r['text'] for r in manifest if r['split']=='train'}
    counts = Counter()
    for r in rows:
        r['seen_in_training'] = r['target'] in train_text
        if r['target'] and r['adapter'] != r['target']:
            if r['raw_iou'] < .5:
                kind = 'detection'
            elif not r['adapter_hit']:
                kind = 'filter'
            elif r['oracle_single'] == r['target']:
                kind = 'crop_sensitive'
            else:
                kind = 'ocr_even_on_annotated_crop'
            r['diagnosis'] = kind
            counts[kind] += 1
    base, new = (summary(rows,n) for n in ('adapter',chosen))
    unseen = [r for r in rows if r['target'] and not r['seen_in_training']]
    result = dict(selected=chosen, baseline=base, candidate=new, diagnosis=dict(counts),
                  repaired=sum(r['target'] and r['adapter']!=r['target'] and r[chosen]==r['target'] for r in rows if r['target']),
                  regressed=sum(r['adapter']==r['target'] and r[chosen]!=r['target'] for r in rows if r['target']),
                  unseen={n:summary(unseen,n) for n in ('adapter',chosen)},
                  groups={g:{n:summary([r for r in rows if r['group']==g],n)
                             for n in ('adapter',chosen)} for g in sorted({r['group'] for r in rows})},
                  alternatives={n:summary(rows,n) for n in candidates})
    csv_save(folder/'external_predictions.csv',rows)
    csv_save(folder/'external_failures.csv',[r for r in rows if 'diagnosis' in r])
    (folder/'external_summary.json').write_text(json.dumps(result,indent=2),'utf-8')
    print(result,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--recheck-ccpd',action='store_true')
    args = parser.parse_args()
    main(args.dataset.resolve(),args.recheck_ccpd)
