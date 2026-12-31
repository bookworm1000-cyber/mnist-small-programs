"""Rank by a fixed weighted count & margin on training images only. Optionally
verify the winning model in the original interpreter on all training images."""
from seed import *
from extract import data as train_images
import hashlib,subprocess,json
def select(paths):
    X,y,c=data()
    pts=[]
    seen=set()
    for path in paths:
        s=np.load(path).reshape(-1,47)
        for i,w in enumerate(s):
            raw=b'M'+bytes((w+32).astype('u1'))
            if raw in seen:continue
            seen.add(raw)
            n,z,b,d=stats(X,y,c,w)
            merit=n+.45*z+.27*b+.17*d
            pts.append((float(merit),int(n),int(z),path,i,raw))
    pts.sort(reverse=True)
    for row in pts[:5]:print(row,flush=True)
    print('train candidates',len(pts),flush=True)
    return pts[0]
def freeze(winner):
    score,n,z,path,i,raw=winner
    X,y,c=data()
    u=np.frombuffer(raw,np.uint8,offset=1).astype('i')-32
    assert len(raw)==48 and all(32<=k<=126 for k in raw)
    Z=np.load('F.npy').astype('d')@c[u]
    assert np.all((Z==Z.max(1,keepdims=True)).sum(1)==1)
    pred=Z.argmax(1)
    assert (pred==y).sum()==n
    out=Path('digits48.lm')
    if out.exists():assert out.read_bytes()==raw,'model already locked'
    out.write_bytes(raw)
    sha=hashlib.sha256(raw).hexdigest()
    print('Locked',sha,flush=True)
    args=['lm.exe','--batch',str(out)]
    check=subprocess.run(args,input=train_images().tobytes(),capture_output=True,check=True)
    actual=np.fromstring(check.stdout.decode(),dtype=int,sep='\n')
    assert len(actual)==60000 and np.array_equal(actual,pred)
    rec=dict(file=str(out),sha256=sha,nbytes=48,train_correct=n,train_total=60000,train_last_10000=z,model_pool=path,index=i,merit=score,train_prediction_sha256=hashlib.sha256(actual.astype('u1').tobytes()).hexdigest())
    Path('train-results.json').write_text(json.dumps(rec,indent=2))
    print('All native training predictions matched',flush=True)
if __name__=='__main__':
    v=select([a for a in sys.argv[1:] if not a.startswith('--')])
    if '--lock' in sys.argv:freeze(v)
