"""Transfer learning with four ordered plate corners."""
import argparse
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
(ROOT / '.yolo').mkdir(exist_ok=True)
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))
os.environ.setdefault('YOLO_OFFLINE', 'true')
from ultralytics import YOLO
import torch

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    YOLO(str(ROOT / 'weights/yolo26n-pose.pt')).train(
        data=str(ROOT / 'data/detection/dataset.yaml'), imgsz=480, epochs=args.epochs,
        batch=12, device=0 if torch.cuda.is_available() else 'cpu', workers=0,
        project=str(ROOT / 'runs/detection'), name='yolo26_pose', exist_ok=True,
        fliplr=0, flipud=0, mosaic=.3, amp=False, seed=42, plots=False)
