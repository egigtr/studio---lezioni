from tr3 import *
c=cols['BP+fl'];X,Y,W=alza(list(D));n=rete(X[:,c],Y,W,ep=24)
L=[m for m in n if isinstance(m,torch.nn.Linear)]
out=[[[[round(float(v),4) for v in r] for r in l.weight.detach().T],[round(float(v),4) for v in l.bias.detach()]] for l in L]
R='/home/user/studio---lezioni/trascrittore/src/pesi.js';old=open(S+'/pesi_ora.js').read()
i=old.index('globalThis.PESI=')
open(R,'w').write("// Pesi della verifica delle note. PESI: con il secondo ascolto (prove/reali/); PESI1: riserva, solo primo modello (prove/allena.js)\nglobalThis.PESI="+json.dumps(out,separators=(',',':'))+";\nglobalThis.PESI1="+old[i+len('globalThis.PESI='):].split('\n')[0].rstrip()+"\nif(typeof module==='object')module.exports=globalThis.PESI;\n")
