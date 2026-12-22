import sys,glob,os,time;sys.path.insert(0,'/tmp/trascrittore')
import torch,numpy as np,onnxruntime as ort,librosa
from torchlibrosa.stft import Spectrogram
torch.set_num_threads(1);S='/tmp/trascrittore';K=int(sys.argv[1])
sp=Spectrogram(n_fft=2048,hop_length=160,win_length=2048,window='hann',center=True,pad_mode='reflect',freeze_parameters=True)
o=ort.SessionOptions();o.intra_op_num_threads=1;N={f:ort.InferenceSession(f'{S}/gt/{f}.onnx',o,providers=['CPUExecutionProvider']) for f in('fl',)}
J=sorted(glob.glob(f'{S}/banco4/c*.wav'))+[p for p in sorted(glob.glob(f'{S}/banco/*.wav'))]
t0=time.time();n=0
for p in J[K::4]:
    b=p.rsplit('.',1)[0]
    if all(os.path.exists(f'{b}.{f}.npz') for f in N): continue
    x=np.fromfile(p,'float32') if p.endswith('.16') else librosa.load(p,sr=16000)[0]
    x=x/abs(x).max()*.8;T=len(x)//160+1;q=np.pad(x,(16000,176000));out={f:[[],[]] for f in N}
    for a in range(0,len(x),128000):
        w=sp(torch.tensor(q[a:a+160000][None])).numpy()
        for f,s in N.items():
            r=s.run(['on','fr'],{'p':w});[out[f][i].append(r[i][0,100:900]) for i in(0,1)]
    for f in N: np.savez(f'{b}.{f}.npz',reg_onset_output=np.concatenate(out[f][0])[:T].astype('float16'),frame_output=np.concatenate(out[f][1])[:T].astype('float16'))
    n+=1;print(n,len(J[K::4]),round(time.time()-t0),flush=True)
print('finito')
