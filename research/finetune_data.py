"""Cache train/validation OCR scores for matched detector and augmented crops."""
import json
import cv2
import numpy as np
import torch
from modules import ROOT, OriginalDetector, OriginalOCR, rectify
from plate_system import read_image
from evaluate import iou

OUT = ROOT/'runs/ocr/finetune_round2'


def augment(image, rng, variant):
    h,w = image.shape[:2]
    if variant == 'geometry':
        corners = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        shifted = corners + rng.uniform(-1,1,(4,2)).astype(np.float32)*[.055*w,.16*h]
        return cv2.warpPerspective(image,cv2.getPerspectiveTransform(shifted.astype(np.float32),corners),
                                   (w,h),borderMode=cv2.BORDER_REPLICATE)
    ratio = rng.uniform(.48,.84)
    small = cv2.resize(image,(max(8,int(w*ratio)),max(6,int(h*ratio))),interpolation=cv2.INTER_AREA)
    blurred = cv2.resize(small,(w,h))
    noise = rng.normal(0,3,blurred.shape)
    return np.clip(blurred*rng.uniform(.65,1.25)+rng.uniform(-18,18)+noise,0,255).astype(np.uint8)


def prepare(ocr=None, filename='data.npz'):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(42)
    manifest = json.loads((ROOT/'data/manifest.json').read_text('utf8'))
    detector = OriginalDetector()
    ocr = ocr or OriginalOCR()
    x, y, sources, groups, ids = [], [], [], [], []
    val_detection = []
    for row in manifest:
        split = row['split']
        if split not in ('train','val'):
            continue
        image = read_image(ROOT/row['image'])
        truth = rectify(image,row['corners'])
        detected = detector(image)
        overlap, match = max(((iou(row['box'],p[0]),p) for p in detected),
                             key=lambda p:p[0],default=(0.,None))
        crops = {'oracle':truth}
        if overlap >= .5 and not match[3]:
            crops['detector'] = rectify(image,match[1])
        if split == 'val':
            val_detection.append(dict(file=row['image'],detections=detected))
        if split == 'train':
            for kind in ('geometry','blur'):
                crops[kind] = augment(crops.get('detector',truth),rng,kind)
        for kind,crop in crops.items():
            x.append(ocr.scores(crop))
            y.append(row['text'])
            sources.append(kind)
            groups.append(split)
            ids.append(row['image'])
    temp = OUT/('writing_'+filename)
    np.savez_compressed(temp,scores=np.stack(x),target=y,source=sources,split=groups,paths=ids)
    temp.replace(OUT/filename)
    (OUT/'val_detection.json').write_text(json.dumps(val_detection),'utf8')
    print(filename,len(x),flush=True)


if __name__=='__main__':
    from head_ocr import FeatureOCR
    prepare(FeatureOCR(),'features.npz')
