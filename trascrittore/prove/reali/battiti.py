import sys,numpy as np,torch,onnxruntime as ort
S='/tmp/trascrittore';sys.path.insert(0,S+'/gt/src/beat_this')
from beat_this.preprocessing import LogMelSpect
s=ort.InferenceSession(S+'/gt/beat.onnx');print([(i.name,i.shape) for i in s.get_inputs()],[(o.name,o.shape) for o in s.get_outputs()])
def beats(x):
    m=LogMelSpect()(torch.tensor(x)).numpy();T=len(m);B=np.full(T,-99.);D=B.copy()
    for a in range(0,max(1,T-12),1488):
        w=m[a:a+1500];p=np.pad(w,((0,1500-len(w)),(0,0)))[None]
        b,d=s.run(None,{s.get_inputs()[0].name:p.astype('float32')})[:2];n=len(w);b=b.reshape(-1)[:n];d=d.reshape(-1)[:n];lo=6 if a else 0
        B[a+lo:a+n]=b[lo:];D[a+lo:a+n]=d[lo:]
    return B,D
def picchi(B,th=0): return [i for i in range(len(B)) if B[i]>th and B[i]==B[max(0,i-3):i+4].max()]
if __name__=='__main__':
    x=np.fromfile(S+'/gs/caruso.22','float32');B,D=beats(x)
    for nome,A in(('beat',B),('uno',D)):
        P=picchi(A,-1);print(nome,len(P),' '.join(f'{i/50:.2f}({A[i]:.1f})' for i in P))
    P=[i/50 for i in picchi(B)];print('bpm',' '.join(f'{60/(b-a):.0f}' for a,b in zip(P,P[1:])))
