"""Reproduce training of the 44-byte candidate, omitting geometry selection."""
from search import *
cfg=cfgs[0]
dr=(4,7,14)
f,y=data(cfg)
x=norm(project(f,dr))
initial=init(x,y,seed=46,n=12,steps=440)
pool=fit(x,y,initial,99,300)
z,w=max(pool,key=lambda item:item[0]@[.24,.19,.04,.35,.18])
log('validation',z.tolist())
out=pack(cfg,dr,w)
P('replayed.r4').write_bytes(out)
log('model',len(out),out.hex(),hashlib.sha256(out).hexdigest())
