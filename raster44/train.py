"""Independent trainer for stock Raster4, with the directional features in Kane1440's Ring46."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import time, numpy as np, gzip, pathlib, hashlib, sys, itertools
P=pathlib.Path
T=time.time()
def log(*a):print(round(time.time()-T,1),*a,flush=True)
def train():
 def get(name,b,h):
  dat=(P('data')/('train-'+name+'-ubyte.gz')).read_bytes()
  assert hashlib.sha256(dat).hexdigest()==h
  return np.frombuffer(gzip.decompress(dat),np.uint8,offset=b)
 return get("images-idx3",16,'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609').reshape(-1,28,28), get("labels-idx1",8,'3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c').astype('i')
def chunk(x,cfg):
 shear,floor,h,gx,gy,beta=cfg
 i,r,c=np.nonzero(x)
 z=x[i,r,c].astype('d')
 def total(t):return np.bincount(i,t,minlength=len(x))
 m=total(z).clip(1)
 v=r-(total(z*r)/m)[i]
 u=c-(total(z*c)/m)[i]-shear/8*v*(total(z*c*v)/total(z*v*v).clip(1))[i]
 def kernels(coord,n,g):
  if floor>=0:coord=coord/(np.sqrt(total(z*coord**2)/m)[i]+floor/8)
  d=g/4*coord-(np.arange(n)[:,None]-(n-1)/2)
  return np.exp(-beta/4*d*d)
 U=kernels(u,3,gx)
 V=kernels(v,h,gy)
 a=np.pad(x.astype('f'),((0,0),(2,2),(2,2)))
 def at(d,e):return a[i,r+2+d,c+2+e]
 f=z*(at(0,-2)+at(0,2)-at(-2,0)-at(2,0))
 g=z*(at(-1,-1)+at(1,1)-at(-1,1)-at(1,-1))
 return np.stack([total(q*t) for z0 in (f,g) for b in V for q in [b*z0] for t in U],1)
def data(cfg):
 x,y=train()
 blocks=[]
 for a in range(0,len(x),500):blocks.append(chunk(x[a:a+500],cfg).astype('f'))
 return np.vstack(blocks),y
def project(x,dr):
 return np.ascontiguousarray(np.delete(x.reshape(len(x),2,-1),np.array(dr,dtype='i'),axis=2).reshape(len(x),-1))
def norm(f):return np.ascontiguousarray(f/np.linalg.norm(f,axis=1,keepdims=True).clip(1e-6))
def pack(cfg,dr,w):
 s,p,h,u,v,b=cfg
 instr=f'56{s:x}'+('' if p<0 else f'7{p:x}')+f'182924a3{h:x}{u:x}{v:x}{b:x}'+''.join(f'b{k:x}' for k in sorted(dr,reverse=True))+'cda'
 bits=np.packbits(w.T.astype('u1'))
 a=instr+bits.tobytes().hex()[:w.size//4]+'ef'
 if len(a)%2:a+='0'
 z=bytes.fromhex(a)
 assert len(z)<=45
 return z
def init(x,y,seed=1,n=8,steps=360):
 rng=np.random.default_rng(seed)
 w=rng.uniform(0.03,.97,(n,x.shape[1],10)).astype('f')
 one=np.eye(10,dtype='f')[y]
 m=np.zeros_like(w)
 v=m.copy()
 boost=rng.uniform(7.5,12,(n,1,1)).astype('f')
 reg=rng.uniform(.009,.035,(n,1,1)).astype('f')
 for t in range(steps):
  ii=rng.integers(0,50000,768)
  a=x[ii]
  z=a@(w*boost)
  np.exp(z,out=z)
  z/=z.sum(-1,keepdims=True)
  grad=a.T@(z-one[ii])+reg*768*(t/steps)**3*(0.5-w)
  m*=.85
  m+=.15*grad
  v*=.95
  v+=.05*(grad*grad)
  w-=.04*(1-.75*t/steps)*m/(v+.0001)**.5
  np.clip(w,0,1,out=w)
 return (w>.5).astype('f')
def measure(x,y,w):
 s=x@w
 a=s[np.arange(len(s)),y].copy()
 s[np.arange(len(s)),y]=-1e4
 margin=a-s.max(axis=1)
 return (round(float((margin[:50000]>0).mean())*100,3),int((margin[50000:]>0).sum()),round(50+50*float(np.tanh(margin*6).mean()),4))
def key(f,y,dr):
 x=norm(project(f[:9000],dr))
 w=np.linalg.solve(x.T@x+1.2*np.eye(x.shape[1]),x.T@np.eye(10)[y[:9000]])
 return np.mean((x@w).argmax(1)==y[:9000])
cfgs=[(7,4,5,4,6,6),(7,4,4,4,5,6),(7,-1,5,1,1,5)]
if __name__=='__main__':
 for j,cfg in enumerate(cfgs):
  f,y=data(cfg)
  log('loaded',cfg)
  if j==0: f.tofile('grid.f32')
  k=[3,0,2][j]
  opts=sorted(((key(f,y,dr),dr) for dr in itertools.combinations(range(3*cfg[2]),k)),reverse=True)
  log(opts[:10])
  archive=[]
  for a,dr in opts[:10]:
   x=norm(project(f,dr))
   ww=init(x,y)
   z=[measure(x,y,w) for w in ww]
   log(dr,sorted(z,reverse=True)[:3])
   archive.append((dr,ww,z))
   np.savez(f'seed{j}.npz',drops=np.array([q[0] for q in archive]),w=np.array([q[1] for q in archive]),z=np.array([q[2] for q in archive]))
