# Converte il modello Demucs a 6 strumenti (Meta, MIT) in ONNX: entrano forma d'onda e spettro, escono voce e chitarra.
import sys,glob,torch,numpy as np,onnx,time
sys.path.insert(0,glob.glob('src/demucs-*')[0])
from demucs.states import load_model
torch.backends.mha.set_fastpath_enabled(False)
m=load_model('6s.th').float().eval(); m.use_train_segment=False
N=343980; 
def I3(x): return torch.stack([x[:,3],x[:,4],x[:,2]+x[:,5]],1) # voce, chitarra, tastiere e altri
class W(torch.nn.Module):
    def __init__(s): super().__init__(); s.m=m
    def forward(s,mix,mag):
        cap={}
        m._spec=lambda x: None; m._magnitude=lambda z: mag
        def mask(z,x): cap['m']=x; return x
        m._mask=mask; m._ispec=lambda z,l: 0.
        xt=m(mix); del m._spec,m._magnitude,m._mask,m._ispec
        return I3(cap['m']),I3(xt)
if __name__=='__main__':
    torch.manual_seed(0); mix=torch.randn(1,2,N)*.1; z=m._spec(mix); mag=type(m)._magnitude(m,z)
    w=W()
    with torch.no_grad():
        ref=I3(m(mix)); a,b=w(mix,mag)
        rec=m._ispec(type(m)._mask(m,z,a),N)+b; print('ricomposto',(rec-ref).abs().max().item(),mag.shape)
        torch.onnx.export(w,(mix,mag),'dm.onnx',input_names=['mix','mag'],output_names=['spec','onda'],opset_version=17,dynamo=False,do_constant_folding=True)
    g=onnx.load('dm.onnx'); print(len(g.graph.node),sorted({n.op_type for n in g.graph.node}))
    # pesi a 16 bit (come gli originali), riportati a 32 al caricamento
    from onnx import numpy_helper as H,helper as h,TensorProto as T
    new=[];casts=[];tot=0
    for t in g.graph.initializer:
        x=H.to_array(t)
        if x.dtype==np.float32 and x.size>64:
            y=x.astype(np.float16); new.append(H.from_array(y,t.name+'_h')); casts.append(h.make_node('Cast',[t.name+'_h'],[t.name],to=T.FLOAT)); tot+=y.nbytes
        else: new.append(t)
    del g.graph.initializer[:]; g.graph.initializer.extend(new); nodes=list(g.graph.node); del g.graph.node[:]; g.graph.node.extend(casts+nodes)
    big=[n for n in nodes if n.op_type=='Constant' and n.attribute[0].t.ByteSize()>1e6]; print('costanti grandi',[(n.output[0],n.attribute[0].t.ByteSize()) for n in big])
    onnx.checker.check_model(g); onnx.save(g,'dm16.onnx'); print('pesi MB',tot/1e6)
    import onnxruntime as o; s=o.InferenceSession('dm16.onnx'); t=time.time(); A,B=s.run(None,{'mix':mix.numpy(),'mag':mag.numpy()}); print('tempo',time.time()-t,'diff',abs(A-a.numpy()).max(),abs(B-b.numpy()).max(),'scala',abs(a.numpy()).max(),abs(b.numpy()).max())
