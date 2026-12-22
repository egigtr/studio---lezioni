import sys,torch,numpy as np
S='/tmp/trascrittore'
sys.path.insert(0,S+'/gt/src/piano_transcription_inference')
from piano_transcription_inference.models import Regress_onset_offset_frame_velocity_CRNN as Net
import numpy.dtypes as nd
SAFE=[(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.ndarray,np.dtype]+[getattr(nd,n) for n in dir(nd) if n.endswith('DType')]
def carica(f):
    with torch.serialization.safe_globals(SAFE): d=torch.load(f'{S}/gt/{f}.pth',map_location='cpu',weights_only=True)
    m=d.get('model',d); m=m.get('note_model',m)
    n=Net(100,88); r=n.load_state_dict(m,strict=False); print(f,{k:type(v).__name__ for k,v in d.items()},'mancanti',r.missing_keys[:4],'in più',r.unexpected_keys[:4]); return n.eval()
