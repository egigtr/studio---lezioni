import sys,io,json,pyarrow.parquet as pq,soundfile as sf,librosa,os
S='/tmp/trascrittore/gs'
for r in pq.ParquetFile(sys.argv[1]).read(columns=['track_id','tempo_bpm','notes','beats_s','audio_mono_mic']).to_pylist():
    x,sr=sf.read(io.BytesIO(r['audio_mono_mic']['bytes']),dtype='float32'); x=x if x.ndim==1 else x.mean(1)
    for q,n in((16000,'16'),(22050,'22')): librosa.resample(x,orig_sr=sr,target_sr=q).astype('float32').tofile(f"{S}/{r['track_id']}.{n}")
    json.dump({k:r[k] for k in('tempo_bpm','notes','beats_s')},open(f"{S}/{r['track_id']}.json",'w'))
