"""Compare classifier, feature context and score adapter fine-tuning."""
from collections import Counter
import csv
import json
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from finetune_data import OUT
from head_ocr import FeatureOCR, FeatureHead
from modules import ROOT, TOKENS, decode
from ocr import CTCAdapter
from evaluate import edit_distance

EXPERIMENTS = {
    'linear_clean': ('linear', ('oracle',), False),
    'linear_detected': ('linear', ('oracle','detector'), False),
    'linear_aug': ('linear', ('oracle','detector','geometry','blur'), False),
    'linear_balanced': ('linear', ('oracle','detector','geometry','blur'), True),
    'context_aug': ('context', ('oracle','detector','geometry','blur'), False),
    'context_balanced': ('context', ('oracle','detector','geometry','blur'), True),
    'adapter_aug': ('adapter', ('oracle','detector','geometry','blur'), False),
    'adapter_balanced': ('adapter', ('oracle','detector','geometry','blur'), True),
}


def train(name, settings, data, base, epochs=24):
    kind, sources, balance = settings
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_mask = (data['split']=='train') & np.isin(data['source'],sources)
    val_mask = (data['split']=='val') & (data['source']=='detector')
    labels = data['target']
    x = data['scores']
    if kind == 'adapter':
        logits = x @ base.weight.T + base.bias
        logits -= logits.max(-1,keepdims=True)
        p = np.exp(logits)
        x = np.log(np.clip(p/p.sum(-1,keepdims=True),1e-7,1.))
        model = CTCAdapter()
        saved = torch.load(ROOT/'runs/ocr/adapter/best.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(saved['model'])
    else:
        model = FeatureHead(base.weight,base.bias,deep=kind=='context')
    model.to(device)
    original = [p.detach().clone() for p in model.parameters()]
    freq = Counter(w[0] for w in labels[train_mask])
    weights = np.array([min(3.,(max(freq.values())/freq[w[0]])**.35) if balance else 1.
                        for w in labels[train_mask]],np.float32)
    weights /= weights.mean()
    tokens = torch.tensor([[TOKENS.index(c) for c in text] for text in labels[train_mask]])
    loader = DataLoader(TensorDataset(torch.from_numpy(x[train_mask]),tokens,torch.from_numpy(weights)),
                        batch_size=64,shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00035 if kind=='adapter' else .001)
    loss_fn = nn.CTCLoss(reduction='none')
    vals = torch.from_numpy(x[val_mask]).to(device)
    truth = labels[val_mask]
    folder = OUT/name
    folder.mkdir(exist_ok=True)
    best = (-1,0)
    with (folder/'history.csv').open('w',encoding='utf8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch','train_loss','val_correct','val_edits','val_count'])
        for epoch in range(epochs+1):
            model.train()
            losses = []
            if epoch:
                for a,b,w in loader:
                    logits = model(a.to(device)).log_softmax(-1).transpose(0,1).contiguous()
                    lens = torch.full((len(b),),b.shape[1],dtype=torch.long)
                    time = torch.full((len(b),),logits.shape[0],dtype=torch.long)
                    loss = (loss_fn(logits,b.to(device),time,lens)*w.to(device)/b.shape[1]).mean()
                    loss += .03*sum((p-q).square().mean() for p,q in zip(model.parameters(),original))
                    if not torch.isfinite(loss):
                        raise ValueError('Invalid CTC loss')
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),5.)
                    optimizer.step()
                    losses.append(loss.item())
            model.eval()
            with torch.inference_mode():
                pred = [decode(p)[0] for p in model(vals).softmax(-1).cpu().numpy()]
            exact = sum(a==b for a,b in zip(pred,truth))
            edits = sum(edit_distance(a,b) for a,b in zip(pred,truth))
            if (exact,-edits) > best:
                best = (exact,-edits)
                torch.save(dict(kind=kind,deep=kind=='context',epoch=epoch,model=model.state_dict()),
                           folder/'best.pt')
            writer.writerow([epoch,float(np.mean(losses)) if losses else '',exact,edits,len(truth)])
    info = dict(architecture=kind, crop_sources=sources, balanced=balance,
                train_crops=int(train_mask.sum()),val_crops=int(val_mask.sum()),
                val_correct=best[0],val_edits=-best[1])
    (folder/'training.json').write_text(json.dumps(info,indent=2),'utf8')
    print(name,info,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    base = FeatureOCR()
    with np.load(OUT/'features.npz') as data:
        for name,settings in EXPERIMENTS.items():
            train(name,settings,data,base)
