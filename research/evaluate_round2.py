"""Select on validation, then compare fixed checkpoints on both recheck sets."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from modules import ROOT, OriginalDetector, Pipeline, decode
from evaluate import edit_distance, iou
from finetune_data import OUT
from finetune_round2 import EXPERIMENTS
from head_ocr import FeatureOCR, FeatureHead
from ocr import CTCAdapter
from plate_system import plate_color, read_image, ROOT as LEGACY
from refine_ocr import refine
from study_errors import csv_save

RESULT = ROOT/'results/finetune_round2'


@torch.inference_mode()
def infer(rows, base, detector, models):
    records = []
    for path,group,truth in rows:
        image = read_image(path)
        detections = detector(image)
        cache = {}
        text = truth['text']

        def recognize(crop,name):
            key = (crop.shape,crop.tobytes())
            if key not in cache:
                original, f = base.pair(crop)
                features = torch.from_numpy(f[None])
                logits = torch.from_numpy(np.log(np.clip(original[None],1e-7,1.)))
                blue = plate_color(crop)=='蓝色'
                predictions = {}
                for model_name,(kind,model) in models.items():
                    if model_name != 'adapter' and not blue:
                        continue
                    p = model(logits if kind=='adapter' else features)[0].softmax(-1).numpy()
                    if model_name=='adapter':
                        predictions['adapter'] = decode(p)
                        predictions['adapter_beam'] = refine(original,p,blue,'beam')
                    else:
                        predictions[model_name] = refine(original,p,True,'beam')
                cache[key] = predictions
            predictions = cache[key]
            return predictions.get(name,predictions['adapter_beam'])

        row = dict(file=path.name,group=group,target=text)
        for name in ('adapter','adapter_beam',*(n for n in models if n!='adapter')):
            system = Pipeline(lambda _: detections,lambda crop: recognize(crop,name),library=False)
            plates,_ = system.process(image)
            overlap,match = max(((iou(truth['box'],p.box),p) for p in plates if truth['box'] is not None),
                                key=lambda p:p[0],default=(0.,None))
            hit = overlap>=.5
            row[name] = match.text if hit else ''
            row[name+'_hit'] = int(hit)
            row[name+'_extra'] = len(plates)-int(hit)
        records.append(row)
    return records


def metrics(records,name):
    valid = [r for r in records if r['target']]
    edits = sum(edit_distance(r['target'],r[name]) for r in valid)
    chars = sum(len(r['target']) for r in valid)
    return dict(exact=sum(r[name]==r['target'] for r in valid),ocr_targets=len(valid),
                errors=edits,cer=edits/chars if chars else None,
                hits=sum(r[name+'_hit'] for r in records),extra=sum(r[name+'_extra'] for r in records))


def main(dataset):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    RESULT.mkdir(exist_ok=True)
    manifest = json.loads((ROOT/'data/manifest.json').read_text('utf8'))
    external = json.loads((dataset/'manifest.json').read_text('utf-8-sig'))
    train_text = {r['text'] for r in manifest if r['split']=='train'}
    base = FeatureOCR()
    detector = OriginalDetector()
    models = {}
    for name in ('adapter',*EXPERIMENTS):
        path = ROOT/'runs/ocr/adapter/best.pt' if name=='adapter' else OUT/name/'best.pt'
        save = torch.load(path,map_location='cpu',weights_only=True)
        kind = save['kind']
        model = CTCAdapter() if kind=='adapter' else FeatureHead(base.weight,base.bias,save['deep'])
        model.load_state_dict(save['model'])
        models[name] = kind,model.eval()
    names = ('adapter','adapter_beam',*EXPERIMENTS)

    def process(subset,rows):
        records = infer(rows,base,detector,models)
        csv_save(RESULT/f'{subset}.csv',records)
        return records,{name:metrics(records,name) for name in names}

    val, scores = process('validation',[(ROOT/r['image'],r['category'],r) for r in manifest if r['split']=='val'])
    baseline = scores['adapter_beam']
    eligible = [n for n in names if scores[n]['extra']<=baseline['extra'] and scores[n]['hits']>=baseline['hits']]
    chosen = max(eligible,key=lambda n:(scores[n]['exact'],n=='adapter_beam',-scores[n]['errors']))
    info = dict(selected=chosen,validation=scores)
    (RESULT/'selection.json').write_text(json.dumps(info,indent=2),'utf8')
    print('validation',chosen,{n:m['exact'] for n,m in scores.items()},flush=True)
    old_test = [(ROOT/r['image'],r['category'],r) for r in manifest if r['split']=='test']
    old_test.extend((p,'legacy_negative',dict(text=None,box=None))
                    for p in sorted((LEGACY/'samples/ccpd/ccpd_np').glob('*.jpg')))
    _,info['ccpd_test_recheck'] = process('ccpd_test_recheck',old_test)
    rows,info['external_recheck'] = process('external_recheck',[(dataset/r['file'],r['plate_group'],r['plates'][0])
                                                               for r in external])
    unseen = [r for r in rows if r['target'] and r['target'] not in train_text]
    info['external_unseen'] = {n:metrics(unseen,n) for n in names}
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    info['external_groups'] = {g:{n:metrics(v,n) for n in names} for g,v in groups.items()}
    info['paired_external'] = {n:dict(fixed=sum(r[n]==r['target'] and r['adapter_beam']!=r['target'] for r in rows if r['target']),
                                      regressed=sum(r[n]!=r['target'] and r['adapter_beam']==r['target'] for r in rows if r['target']))
                               for n in names}
    (RESULT/'summary.json').write_text(json.dumps(info,indent=2),'utf8')
    for label in ('ccpd_test_recheck','external_recheck','external_unseen'):
        print(label,{n:m['exact'] for n,m in info[label].items()},flush=True)


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]).resolve())
