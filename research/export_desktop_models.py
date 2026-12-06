"""Convert the existing validated weights to portable ONNX models."""
from pathlib import Path
import sys
import onnx
from onnx import TensorProto, helper as h, numpy_helper as nh
import numpy as np
import torch
from modules import ROOT, LEGACY_ROOT


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    adapted = torch.load(ROOT/'runs/ocr/adapter/best.pt',map_location='cpu',weights_only=True)['model']
    names = ['network.0.weight','network.0.bias','network.2.weight','network.2.bias']
    weights = [nh.from_array(adapted[k].numpy(),name) for k,name in zip(names,('w1','b1','w2','b2'))]
    nodes = [
        h.make_node('Transpose',['log_probabilities'],['nct'],perm=[0,2,1]),
        h.make_node('Conv',['nct','w1','b1'],['x'],pads=[1,1]),
        h.make_node('Div',['x','sqrt2'],['x_scaled']),
        h.make_node('Erf',['x_scaled'],['erf']),
        h.make_node('Add',['erf','one'],['erf_plus']),
        h.make_node('Mul',['x','half'],['x_half']),
        h.make_node('Mul',['x_half','erf_plus'],['gelu']),
        h.make_node('Conv',['gelu','w2','b2'],['context']),
        h.make_node('Transpose',['context'],['residual'],perm=[0,2,1]),
        h.make_node('Add',['log_probabilities','residual'],['logits']),
        h.make_node('Softmax',['logits'],['probabilities'],axis=-1),
    ]
    weights.extend(nh.from_array(np.array(v,np.float32),name)
                   for name,v in [('sqrt2',np.sqrt(2)),('one',1),('half',.5)])
    graph = h.make_graph(nodes,'research_adapter',
                         [h.make_tensor_value_info('log_probabilities',TensorProto.FLOAT,[1,20,78])],
                         [h.make_tensor_value_info('probabilities',TensorProto.FLOAT,[1,20,78])],weights)
    model = h.make_model(graph,opset_imports=[h.make_operatorsetid('',13)],ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model,out/'research_adapter.onnx')
    linear = torch.load(ROOT/'runs/ocr/finetune_round2/linear_detected/best.pt',
                        map_location='cpu',weights_only=True)
    assert linear['kind']=='linear' and not linear['deep']
    model = onnx.load(LEGACY_ROOT/'assets/models/rpv3_mdict_160_r3.onnx')
    matmul,add,softmax = list(model.graph.node)[-3:]
    assert (matmul.op_type,add.op_type,softmax.op_type)==('MatMul','Add','Softmax')
    initializers = {p.name:p for p in model.graph.initializer}
    for old_key, new_array in [
        (matmul.input[1],linear['model']['linear.weight'].numpy().T),
        (next(key for key in add.input if key in initializers),linear['model']['linear.bias'].numpy()),
    ]:
        initializers[old_key].CopyFrom(nh.from_array(new_array.copy(),old_key))
    onnx.checker.check_model(model)
    onnx.save(model,out/'research_linear.onnx')


if __name__ == '__main__':
    export(Path(sys.argv[1]).resolve())
