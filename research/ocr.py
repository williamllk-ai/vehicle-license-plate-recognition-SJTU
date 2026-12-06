"""CTC output adaptation and two interchangeable sequence encoders."""
import cv2
import numpy as np
import torch
from torch import nn
from modules import TOKENS, OriginalOCR, decode

N_CLASSES = len(TOKENS)
ONNX_CLASSES = 78  # ONNX includes one class beyond the upstream token list.


class CTCAdapter(nn.Module):
    """Keep pretrained OCR frozen and learn a residual temporal output layer."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Conv1d(ONNX_CLASSES, 96, 3, padding=1),
                                     nn.GELU(), nn.Conv1d(96, ONNX_CLASSES, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, log_probs):
        return log_probs + self.network(log_probs.transpose(1, 2)).transpose(1, 2)


class SequenceOCR(nn.Module):
    def __init__(self, kind):
        super().__init__()
        layers = []
        for a, b, stride in [(3, 32, 2), (32, 64, 2), (64, 96, (2, 1)), (96, 96, (2, 1))]:
            layers.extend([nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.GELU()])
        self.cnn = nn.Sequential(*layers)
        self.kind = kind
        if kind == 'bigru':
            self.sequence = nn.GRU(96, 48, num_layers=2, batch_first=True,
                                   bidirectional=True, dropout=.1)
        else:
            self.position = nn.Parameter(torch.zeros(1, 40, 96))
            layer = nn.TransformerEncoderLayer(96, 4, 192, dropout=.1, batch_first=True, norm_first=True)
            self.sequence = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(96, N_CLASSES)

    def forward(self, image):
        tokens = self.cnn(image).mean(2).transpose(1, 2)
        if self.kind == 'bigru':
            tokens, _ = self.sequence(tokens)
        else:
            tokens = self.sequence(tokens + self.position)
        return self.head(tokens)


def image_tensor(image):
    return cv2.resize(image, (160, 48)).transpose(2, 0, 1).astype(np.float32) / 127.5 - 1


def base_logits(recognizer, image):
    return np.log(np.clip(recognizer.scores(image), 1e-7, 1.0))


class TorchOCR:
    def __init__(self, checkpoint, device='cpu'):
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        self.kind = state['kind']
        self.device = device
        self.original = OriginalOCR() if self.kind == 'adapter' else None
        self.model = CTCAdapter() if self.original else SequenceOCR(self.kind)
        self.model.load_state_dict(state['model'])
        self.model.to(device).eval()

    @torch.inference_mode()
    def scores(self, crop, original_scores=None):
        if self.original:
            p = self.original.scores(crop) if original_scores is None else original_scores
            x = np.log(np.clip(p, 1e-7, 1.0))
        else:
            x = image_tensor(crop)
        return self.model(torch.from_numpy(x[None]).to(self.device))[0].softmax(-1).cpu().numpy()

    def __call__(self, crop):
        return decode(self.scores(crop))
