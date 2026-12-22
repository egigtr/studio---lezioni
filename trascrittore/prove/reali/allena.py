import json,glob,os,sys,numpy as np,torch
torch.set_num_threads(4);S='/tmp/trascrittore'
D={}
for f in glob.glob(S+'/ft2/*.json'):
    i=os.path.basename(f)[:-5]
    if i=='caruso': continue
    d=json.load(open(f))
    if d['I']: D[i]=(np.array(d['I'],'float32'),np.array([n[2]>=0 for n in d['n']],'float32'),d['nv'],d)
nb=len(next(iter(D.values()))[0][0]);B=nb-6
S0=list(range(B));cols={'BP+fl':list(range(nb))}
def alza(ids): return np.concatenate([D[i][0] for i in ids]),np.concatenate([D[i][1] for i in ids]),np.concatenate([np.full(len(D[i][1]),1. if i[0]=='0' else .5,'float32') for i in ids])
def rete(X,Y,W,ep=16,seed=0,h=(40,20)):
    torch.manual_seed(seed);X,Y,W=map(torch.tensor,(X,Y,W));n=torch.nn.Sequential(torch.nn.Linear(X.shape[1],h[0]),torch.nn.ReLU(),torch.nn.Dropout(.15),torch.nn.Linear(h[0],h[1]),torch.nn.ReLU(),torch.nn.Linear(h[1],1))
    o=torch.optim.AdamW(n.parameters(),3e-3,weight_decay=1e-3);N=len(X);sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,ep)
    for e in range(ep):
        p=torch.randperm(N)
        for a in range(0,N,1024):
            b=p[a:a+1024];l=(torch.nn.functional.binary_cross_entropy_with_logits(n(X[b])[:,0],Y[b],reduction='none')*W[b]).mean();o.zero_grad();l.backward();o.step()
        sc.step()
    return n.eval()
def misura(ids,P,th):
    ok=q=v=ac=nc=0
    for i in ids:
        p=P[i]>=th;d=D[i][3];y=D[i][1]>0;ok+=(p&y).sum();q+=p.sum();v+=D[i][2]
        presi={d['n'][j][2] for j in np.where(p&y)[0]};V=sorted((t,k) for k,(t,m) in enumerate(d['V']));g=[]
        for t,k in V+[(1e9,-1)]:
            if g and t-g[0][0]>=.03:
                if len(g)>1: nc+=1;ac+=all(z[1] in presi for z in g)
                g=[]
            g.append((t,k))
    return f'F1 {200*ok/(q+v):.1f} trovate {100*ok/v:.0f}% corrette {100*ok/q:.0f}% accordi {100*ac/max(1,nc):.0f}%'
if __name__=='__main__':
    real=[i for i in D if i[0]=='0'];syn=[i for i in D if i[0]=='c'];G=sorted({i[:2] for i in real});tipo=lambda i:'fing' if int(i[1:])%5<2 and int(i[1:])<220 or (int(i[1:])>=220 and int(i[1:])%2) else 'riff';print(len(real),len(syn),G,nb)
    for nome,c in cols.items():
        P={}
        for k,g in enumerate(G):
            te=[i for i in real if i[:2]==g]+syn[k::len(G)];X,Y,W=alza([i for i in D if i not in te]);
            if nome=='solo BP': m=X[:,B]<=0;X,Y,W=X[m],Y[m],W[m]
            n=rete(X[:,c],Y,W)
            for i in te:
                with torch.no_grad(): P[i]=torch.sigmoid(n(torch.tensor(D[i][0][:,c]))[:,0]).numpy()
                if nome=='solo BP': P[i][D[i][0][:,B]>0]=0
        for t in((.4,) if nome!='BP+fl' else (.3,.4,.5)):
            print(f'{nome:9}',t,'| melodie',misura([i for i in real if 'solo' in i],P,t),'| accomp.',misura([i for i in real if 'comp' in i],P,t),'| finger',misura([i for i in syn if tipo(i)=='fing'],P,t),'| riff',misura([i for i in syn if tipo(i)=='riff'],P,t))
