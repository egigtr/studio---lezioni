import onnx,numpy as np,sys
from onnx import numpy_helper as nh,helper,TensorProto as T
S='/tmp/trascrittore'
m=onnx.load(f'{S}/gt/{sys.argv[1]}.onnx');g=m.graph
# tolgo l'uscita della forza, che il programma non usa come risultato
del g.output[2]
cast=[];new=[]
for t in g.initializer:
    a=nh.to_array(t)
    if a.dtype==np.float32 and a.size>64 and abs(a).max()<6e4:
        new.append(nh.from_array(a.astype(np.float16),t.name+'_h'));cast.append(helper.make_node('Cast',[t.name+'_h'],[t.name],to=T.FLOAT))
    else: new.append(t)
del g.initializer[:];g.initializer.extend(new);n=list(g.node);del g.node[:];g.node.extend(cast+n)
onnx.checker.check_model(m);onnx.save(m,sys.argv[2])
import onnxruntime as ort,os
x=np.random.rand(1,1,1001,1025).astype('float32')*np.random.rand(1025).astype('float32')
a=ort.InferenceSession(f'{S}/gt/{sys.argv[1]}.onnx').run(['on','fr'],{'p':x});b=ort.InferenceSession(sys.argv[2]).run(None,{'p':x});print(os.path.getsize(sys.argv[2])/1e6,[float(abs(u-v).max()) for u,v in zip(a,b)])
