"""Recompute answer digests using the unmodified public Raster4 interpreter."""
import os, sys, hashlib, gzip, json
from pathlib import Path
import numpy as np
def sha(x):return hashlib.sha256(x).hexdigest()
assert sha(Path('raster.py').read_bytes())=='4a09ad6767159c7491d02edad42842a9c847756ea1ec927d9370cdf803ed01b1'
import raster
p=Path("digits.r4").read_bytes()
assert len(p)==44 and sha(p)=='11a54ac54d5d1ece6ed3b695102d56ce26a7072b2579e788360cb8e1e1a66aa8'
assert p[:13].hex()=='56774182924a35466beb7b4cda' and p[43:]==bytes.fromhex('ef')
data=Path(sys.argv[1] if len(sys.argv)>1 else 'data')
for task in sys.argv[2:] or ['test']:
    prefix={'test':'t10k','qmnist':'qmnist-test','train':'train','shifted':'t10k'}[task]
    orig=gzip.open(data/(prefix+'-images-idx3-ubyte.gz'),'rb').read()
    x=np.frombuffer(orig,np.uint8,offset=16).reshape(-1,28,28)
    if task=='qmnist': x=x[10000:]
    if task=='test': assert sha(x.tobytes())=='6d87418db22cc8025d05968bec9bd5c3932904b23485740db143a061a2c9d161'
    pred=np.empty(len(x)*(4 if task=='shifted' else 1),np.uint8)
    def image(i):
        if task!='shifted':return x[i]
        k,j=divmod(i,len(x))
        a,b=((0,1),(0,-1),(1,0),(-1,0))[k]
        return np.pad(x[j],1)[1-a:29-a,1-b:29-b]
    for i in np.random.default_rng(4291).permutation(len(pred)):
        c=raster.run(p,image(i))
        assert int(c)==c and 0<=c<10
        pred[i]=c
    h=sha(pred.tobytes())
    if task=='test':assert h=='902d04c795792bd93b056516f937929f49592c1c10f9d376baa4edada198f814'
    raw=gzip.open(data/(prefix+'-labels-idx'+('2-int' if task=='qmnist' else '1-ubyte')+'.gz'),'rb').read()
    y=np.frombuffer(raw,'>i4',offset=12).reshape(-1,8)[10000:,0] if task=='qmnist' else np.frombuffer(raw,np.uint8,offset=8)
    if task=='shifted': y=np.tile(y,4)
    assert y.shape==pred.shape
    result=dict(split=task,n=len(pred),right=int((pred==y).sum()),answers_sha256=h)
    if task=='test':
        assert sha(y.tobytes())=='ddeff807876a9661a1110d45c266c86239a3a1b7d37da0c3716a7a683c852ff5'
        blank=p[:13]+bytes(30)+p[43:]
        q=np.array([raster.run(blank,im) for im in x[:512]])
        assert np.all(q==0)
        result['zero_weights_check']={'n':len(q),'different':int((q!=pred[:512]).sum()),'predicted_digit':0}
    print(json.dumps(result),flush=True)
    Path(task+'-audit.json').write_text(json.dumps(result,indent=2)+'\n')
