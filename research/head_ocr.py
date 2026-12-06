"""Expose frozen HyperLPR features and adapt its actual linear classifier."""
import numpy as np
import torch
from torch import nn
from modules import ROOT, LEGACY_ROOT, OriginalOCR, decode
from plate_system import plate_color
from refine_ocr import refine


class FeatureOCR:
    def __init__(self):
        import onnx
        import onnxruntime as ort
        from onnx import helper, TensorProto, numpy_helper
        path = LEGACY_ROOT/'assets/models/rpv3_mdict_160_r3.onnx'
        graph = onnx.load(str(path))
        multiply, add, softmax = list(graph.graph.node)[-3:]
        if [multiply.op_type,add.op_type,softmax.op_type] != ['MatMul','Add','Softmax']:
            raise ValueError('Unexpected OCR classifier graph')
        weights = {x.name:numpy_helper.to_array(x) for x in graph.graph.initializer}
        self.weight = weights[multiply.input[1]].T.copy()
        self.bias = weights[next(k for k in add.input if k in weights)].copy()
        graph.graph.output.append(helper.make_tensor_value_info(multiply.input[0],
                                                                TensorProto.FLOAT,[1,20,64]))
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(graph.SerializeToString(),sess_options=options,
                                            providers=['CPUExecutionProvider'])

    def pair(self,crop):
        base, features = self.session.run(None,{'data':OriginalOCR.input_tensor(crop)})
        return base[0], features[0]

    def scores(self,crop):
        return self.pair(crop)[1]


class FeatureHead(nn.Module):
    def __init__(self,weight,bias,deep=False):
        super().__init__()
        self.linear = nn.Linear(64,78)
        self.linear.weight.data.copy_(torch.as_tensor(weight))
        self.linear.bias.data.copy_(torch.as_tensor(bias))
        self.context = None
        if deep:
            self.context = nn.Sequential(nn.Conv1d(64,96,3,padding=1),nn.GELU(),
                                         nn.Conv1d(96,78,3,padding=2,dilation=2))
            nn.init.zeros_(self.context[-1].weight)
            nn.init.zeros_(self.context[-1].bias)

    def forward(self,x):
        logits = self.linear(x)
        if self.context is not None:
            logits = logits + self.context(x.transpose(1,2)).transpose(1,2)
        return logits


class Round2OCR:
    def __init__(self,checkpoint):
        from ocr import CTCAdapter
        self.extractor = FeatureOCR()
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.kind = saved['kind']
        self.model = CTCAdapter() if self.kind=='adapter' else FeatureHead(
            self.extractor.weight,self.extractor.bias,saved['deep'])
        self.model.load_state_dict(saved['model'])
        self.model.eval()
        original = torch.load(ROOT/'runs/ocr/adapter/best.pt',map_location='cpu',weights_only=True)
        self.previous = CTCAdapter()
        self.previous.load_state_dict(original['model'])
        self.previous.eval()

    @torch.inference_mode()
    def __call__(self,crop):
        original, features = self.extractor.pair(crop)
        logits = torch.from_numpy(np.log(np.clip(original[None],1e-7,1.)))
        if plate_color(crop)!='蓝色':
            return decode(self.previous(logits)[0].softmax(-1).numpy())
        x = logits if self.kind=='adapter' else torch.from_numpy(features[None])
        p = self.model(x)[0].softmax(-1).numpy()
        return refine(original,p,True,'beam')
