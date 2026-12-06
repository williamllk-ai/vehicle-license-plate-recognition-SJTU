"""Train and validate on oracle crops; checkpoints are selected on validation only."""
import argparse
import csv
import json
import random
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from modules import ROOT, TOKENS, OriginalOCR, decode
from ocr import CTCAdapter, SequenceOCR, base_logits, image_tensor


def arrays(records, kind, original):
    x, labels, texts = [], [], []
    for row in records:
        if any(c not in TOKENS for c in row['text']):
            continue
        image = cv2.imread(str(ROOT / row['crop']))
        x.append(base_logits(original, image) if kind == 'adapter' else image_tensor(image))
        texts.append(row['text'])
        labels.append([TOKENS.index(c) for c in row['text']])
    width = max(map(len, labels))
    return (torch.from_numpy(np.stack(x)),
            torch.tensor([s + [0]*(width-len(s)) for s in labels]),
            torch.tensor(list(map(len, labels))), texts)


def train(kind, epochs, manifest, device, synthetic=0):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    original = OriginalOCR() if kind == 'adapter' else None
    tx, ty, tl, _ = arrays([r for r in manifest if r['split'] == 'train'], kind, original)
    vx, vy, vl, texts = arrays([r for r in manifest if r['split'] == 'val'], kind, original)
    model = (CTCAdapter() if original else SequenceOCR(kind)).to(device)
    loader = DataLoader(TensorDataset(tx, ty, tl), batch_size=64, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0004 if original else .001)
    criterion = nn.CTCLoss(zero_infinity=False)
    results = ROOT / 'runs/ocr' / (kind + '_syn' if synthetic else kind)
    results.mkdir(parents=True, exist_ok=True)

    def loss(output, target, lengths):
        return criterion(output.log_softmax(-1).transpose(0, 1), target,
                         torch.full((len(output),), output.shape[1], dtype=torch.long), lengths)

    def update(batches):
        losses = []
        model.train()
        for x, target, lengths in batches:
            x = x.to(device)
            if not original:
                x = x * (0.85 + .3*random.random()) + random.uniform(-.12, .12)
            prediction = model(x)
            value = loss(prediction, target.to(device), lengths)
            if not torch.isfinite(value):
                raise ValueError('Non-finite CTC loss')
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(value.item())
        return losses

    if synthetic:
        examples = json.loads((ROOT/'data/ocr/synthetic/manifest.json').read_text('utf-8'))
        sx, sy, sl, _ = arrays(examples, kind, None)
        pretrain = DataLoader(TensorDataset(sx, sy, sl), batch_size=96, shuffle=True)
        with (results/'pretrain.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['epoch', 'synthetic_train_loss'])
            for epoch in range(synthetic):
                value = float(np.mean(update(pretrain)))
                writer.writerow([epoch+1,value])
                stream.flush()
                print(kind, 'pretrain', epoch+1, value, flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)

    best = (-1., float('-inf'))
    with (results / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_exact'])
        for epoch in range(epochs + 1):
            losses = update(loader) if epoch else []
            model.eval()
            with torch.no_grad():
                output = torch.cat([model(batch.to(device)).cpu() for batch in vx.split(64)])
                val_loss = loss(output, vy, vl).item()
                predictions = [decode(p)[0] for p in output.softmax(-1).numpy()]
                exact = sum(a == b for a, b in zip(predictions, texts)) / len(texts)
            score = (exact, -val_loss)
            if score > best:
                best = score
                torch.save(dict(kind=kind, epoch=epoch, model=model.state_dict()), results / 'best.pt')
            row = [epoch, float(np.mean(losses)) if losses else '', val_loss, exact]
            writer.writerow(row)
            stream.flush()
            print(kind, *row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['adapter', 'bigru', 'transformer'])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--synthetic-epochs', type=int, default=0)
    args = parser.parse_args()
    if args.kind == 'adapter' and args.synthetic_epochs:
        parser.error('Synthetic pretraining is for the image recognizers.')
    torch.set_num_threads(4)
    manifest = json.loads((ROOT / 'data/manifest.json').read_text('utf-8'))
    train(args.kind, args.epochs, manifest, 'cuda' if torch.cuda.is_available() else 'cpu', args.synthetic_epochs)
