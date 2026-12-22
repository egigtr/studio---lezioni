import sys;sys.path.insert(0,'/tmp/trascrittore')
import gm,torch,numpy as np,onnx,os,time
from onnx import numpy_helper as nh,TensorProto,helper
torch.set_num_threads(1)
f=sys.argv[1];n=gm.carica(f)
# STFT fuori dal modello: entra lo spettro di potenza (B,1,T,1025); escono solo attacchi e note
class R(torch.nn.Module):
    def __init__(s): super().__init__();s.n=n
    def forward(s,p):
        n=s.n;x=n.logmel_extractor(p);x=n.bn0(x.transpose(1,3)).transpose(1,3)
        f_=n.frame_model(x);o=n.reg_onset_model(x);z=n.reg_offset_model(x);v=n.velocity_model(x)
        o=torch.sigmoid(n.reg_onset_fc(n.reg_onset_gru(torch.cat((o,(o**.5)*v),2))[0]))
        return o,torch.sigmoid(n.frame_fc(n.frame_gru(torch.cat((f_,o,z),2))[0])),v
x=torch.tensor(np.fromfile(gm.S+'/gs/caruso.16','float32')[160000:320000][None]);p=n.spectrogram_extractor(x);r=R().eval()
with torch.no_grad():
    a=r(p);b=n(x);print('uguale',float((a[0]-b['reg_onset_output']).abs().max()),p.shape)
    torch.onnx.export(r,(p,),gm.S+f'/gt/{f}.onnx',input_names=['p'],output_names=['on','fr','ve'],dynamo=False,opset_version=17)
m=onnx.load(gm.S+f'/gt/{f}.onnx');print(sorted({q.op_type for q in m.graph.node}),os.path.getsize(gm.S+f'/gt/{f}.onnx')/1e6)
from onnxruntime.quantization import quantize_dynamic,QuantType
quantize_dynamic(gm.S+f'/gt/{f}.onnx',gm.S+f'/gt/{f}.q8.onnx',weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'])
import onnxruntime as ort
for k in('','.q8'):
    s=ort.InferenceSession(gm.S+f'/gt/{f}{k}.onnx',providers=['CPUExecutionProvider']);t=time.time();q=s.run(None,{'p':p.numpy()});print(k or 'fp32',os.path.getsize(gm.S+f'/gt/{f}{k}.onnx')/1e6,'MB',round(time.time()-t,2),'s','diff max',[float(abs(u-w.numpy()).max()) for u,w in zip(q,a)])
