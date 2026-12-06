"""Run a validated combination or explicitly select a research backend."""
import argparse
import json
import os
from modules import ROOT, OriginalDetector, OriginalOCR, PhotometricOCR, YoloPoseDetector, Pipeline
from ocr import TorchOCR
from refine_ocr import RefinedOCR
from plate_system import read_image, export_results


def build(detector, ocr):
    config = ROOT / '.yolo'
    config.mkdir(exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(config))
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    detect = OriginalDetector() if detector == 'hyperlpr' else YoloPoseDetector(
        ROOT / 'runs/detection/yolo26_pose/weights/best.pt')
    tuned_path = ROOT/'runs/ocr/finetune_round2'
    if ocr == 'tuned':
        candidate = json.loads((ROOT/'results/finetune_round2/selection.json').read_text('utf-8'))['selected']
        if candidate in ('adapter','adapter_beam'):
            ocr = candidate
        else:
            from head_ocr import Round2OCR
            return Pipeline(detect, Round2OCR(tuned_path/candidate/'best.pt'))
    if ocr in ('hyperlpr', 'multiview'):
        recognize = OriginalOCR()
        if ocr == 'multiview':
            recognize = PhotometricOCR(recognize)
    else:
        checkpoint = 'adapter' if ocr == 'adapter_beam' else ocr
        recognize = TorchOCR(ROOT / 'runs/ocr' / checkpoint / 'best.pt')
        if ocr == 'adapter_beam':
            recognize = RefinedOCR(recognize, 'beam')
    return Pipeline(detect, recognize)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--detector', choices=('hyperlpr', 'yolo26'))
    parser.add_argument('--ocr', choices=('hyperlpr', 'adapter', 'adapter_beam', 'tuned', 'multiview', 'bigru', 'transformer',
                                         'bigru_syn', 'transformer_syn'))
    parser.add_argument('--output', default='prediction')
    args = parser.parse_args()
    selected = ROOT / 'results/selected.json'
    config = json.loads(selected.read_text('utf-8')) if selected.exists() else {}
    image = read_image(args.image)
    system = build(args.detector or config.get('detector', 'hyperlpr'),
                   args.ocr or config.get('ocr', 'hyperlpr'))
    plates, timings = system.process(image)
    export_results(args.output, image, plates, timings)
    for plate in plates:
        print(plate.text, plate.color)
