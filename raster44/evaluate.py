"""Select a model from train-only runs and verify the selected file on stock Raster4."""
from train import *
import json
import raster
assert hashlib.sha256(P('raster.py').read_bytes()).hexdigest()=='4a09ad6767159c7491d02edad42842a9c847756ea1ec927d9370cdf803ed01b1'

def freeze():
    assert not P('frozen.json').exists()
    pool=[]
    for filename in sorted(list(P().glob('ref*.npz'))+list(P().glob('pop*.npz'))+list(P().glob('final*.npz'))):
        d=np.load(filename)
        dr=d['drops'].astype('i').tolist()
        cfg=d['cfg'].tolist() if 'cfg' in d else cfgs[0 if len(dr)==3 else 1]
        for z,w in zip(d['z'],d['w']):
            score=z@[.24,.19,.04,.35,.18]
            raw=pack(cfg,dr,w)
            pool.append((score,raw,z.tolist(),dr,cfg,filename.name))
    score,raw,z,dr,cfg,name=max(pool)
    winner=dict(bytes=len(raw),file_hash=hashlib.sha256(raw).hexdigest(),hex=raw.hex(),fit_n=round(50000*z[0]),validation_n=round(10000*z[3]),omit=dr,geometry=cfg,origin=name,candidates=len(pool))
    log(winner)
    P('digits.r4').write_bytes(raw)
    P('frozen.json').write_text(json.dumps(winner,indent=2))

def evaluate():
    raw=P('digits.r4').read_bytes()
    meta=json.loads(P('frozen.json').read_text())
    assert raw.hex()==meta['hex'] and len(raw)<=45
    x=np.frombuffer(gzip.open('data/t10k-images-idx3-ubyte.gz','rb').read(),np.uint8,offset=16).reshape(10000,28,28)
    preds=bytes([int(raster.run(raw,im)) for im in x])
    P('answers.pred').write_bytes(preds)
    # A direct feature calculation checks the trainer against the original interpreter.
    encoded=raw.hex().split('cda',1)[1][:60]
    w=np.unpackbits(np.frombuffer(bytes.fromhex(encoded),np.uint8)).reshape(10,24)
    direct=project(np.vstack([chunk(x[i:i+400],meta['geometry']) for i in range(0,len(x),400)]),meta['omit'])@w.T
    mismatch=int((np.frombuffer(preds,np.uint8)!=direct.argmax(axis=1)).sum())
    ties=int(((direct==direct.max(axis=1,keepdims=True)).sum(1)>1).sum())
    y=gzip.open('data/t10k-labels-idx1-ubyte.gz','rb').read()[8:]
    assert len(y)==len(preds)==10000 and max(preds)<10
    report=dict(score=sum(a==b for a,b in zip(preds,y)),total=len(y),trainer_mismatches=mismatch,ties=ties,prediction_hash=hashlib.sha256(preds).hexdigest(),numpy=np.__version__,image_hash=hashlib.sha256(x.tobytes()).hexdigest(),label_hash=hashlib.sha256(y).hexdigest())
    P('score.json').write_text(json.dumps(report,indent=2))
    log(report)
if __name__=='__main__':{'freeze':freeze,'test':evaluate}[sys.argv[1]]()
