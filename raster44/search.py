"""Optimize the complete binary matrix jointly, with smoothed log likelihood and annealed moves."""
from train import *
import ctypes as ct
kernel=ct.CDLL(str(P('anneal.dll').resolve())).draw
kernel.argtypes=[ct.c_int]*4+[ct.c_void_p]*3+[ct.c_float,ct.c_void_p]
kernel.restype=None

def proposals(x,y,w,rng):
    d,n=w.shape[0],w.size
    I=rng.integers(50000,size=5900)
    J=np.arange(len(I))
    A=x[I]
    temp=rng.uniform(7,15)
    L=A@(w*temp)
    np.exp(L,out=L)
    L/=L.sum(1,keepdims=True)
    scaling=L[J,y[I]]**rng.uniform(.24,.9)
    H=np.zeros((10,d,10,d),dtype='f')
    for c in range(10):
        wt=scaling*temp*L[:,c]
        H[c,:,c,:]=A.T@((wt*(1-L[:,c]))[:,None]*A)
        for k in range(c):
            v=wt*L[:,k]
            use=v>0.0003
            B=A[use]
            H[k,:,c,:]=H[c,:,k,:]=-B.T@(v[use,None]*B)
    H.shape=(n,n)
    L[J,y[I]]-=1
    grad=(L.T@(A*scaling[:,None])).ravel()
    H*=rng.uniform(.78,1.24)
    # Soften curvature in the most constrained directions.
    sig=rng.uniform(12,75)
    R=np.linalg.inv(np.eye(n,dtype='f')+H/sig)
    M=np.ascontiguousarray(R@H)
    G=np.ascontiguousarray(R@grad)
    old=np.ascontiguousarray(w.T).ravel()
    out=np.empty((20,n),'f')
    kernel(n,20,24,int(rng.integers(2**30)),old.ctypes.data,G.ctypes.data,M.ctypes.data,np.diag(M).mean()*.24,out.ctypes.data)
    z=np.unique(out,axis=0)
    z=z[np.any(z!=old,axis=1)]
    delta=z-old
    loss=delta@G+.5*((delta@M)*delta).sum(axis=1)
    q=np.argsort(loss)
    if len(q)>3:q=[q[0],q[1],rng.choice(q[2:])]
    return z[q].reshape(-1,10,d).transpose(0,2,1)

def stat(x,y,w):
    s=x@w
    a=s[np.arange(len(s)),y].copy()
    s[np.arange(len(s)),y]=-100
    m=a-np.max(s,axis=1)
    return np.array([(m[:50000]>0).mean(),np.tanh(m[:50000]*7).mean()*.5+.5,np.tanh(m[:50000]*3.5).mean()*.5+.5,(m[50000:]>0).mean(),np.tanh(m[50000:]*7).mean()*.5+.5])
def fit(x,y,seeds,seed,rounds):
    rng=np.random.default_rng(seed)
    seen=set()
    pool=[]
    def add(z):
        z=np.ascontiguousarray(z,dtype='f')
        key=z.tobytes()
        if key not in seen:
            seen.add(key)
            pool.append((stat(x,y,z),z))
    for w in seeds:add(w)
    for t in range(rounds):
        u=rng.dirichlet([.4,1.8,1.2])
        pool.sort(key=lambda p: p[0][:3]@u,reverse=True)
        del pool[26:]
        a=pool[int(rng.uniform()**2*len(pool))][1].copy()
        if rng.random()<.6:
            b=pool[rng.integers(len(pool))][1]
            if rng.random()<.55:
                mask=rng.uniform(size=len(a))<rng.uniform(.1,.5)
                a[mask]=b[mask]
            else:
                mask=rng.uniform(size=10)<rng.uniform(.1,.5)
                a[:,mask]=b[:,mask]
        elif rng.random()<.6:
            m=rng.choice(a.size,int(rng.integers(1,8)),replace=False)
            a.ravel()[m]=1-a.ravel()[m]
        for z in proposals(x,y,a,rng):add(z)
        if t%40==0:log('step',t,len(seen),np.array([p[0] for p in pool]).max(0))
    pool.sort(key=lambda p:p[0]@[.21,.27,.1,.24,.18],reverse=True)
    return pool
if __name__=='__main__':
    j=int(sys.argv[1]);steps=int(sys.argv[2])
    cfg=cfgs[j]
    if j==0:
        f=np.fromfile('grid.f32',dtype='f').reshape(-1,30)
        y=train()[1]
    else:f,y=data(cfg)
    s=np.load(f'seed{j}.npz')
    for r in sys.argv[3:]:
        dr,ww=s['drops'][int(r)],s['w'][int(r)]
        x=norm(project(f,dr))
        log('case',j,r,dr)
        pool=fit(x,y,ww,413+int(r),steps)
        for scores,w in pool[:3]:
            raw=pack(cfg,dr,w)
            log('top',len(raw),raw.hex(),scores)
        np.savez('pop'+str(j)+'_'+r+'.npz',drops=dr,w=np.array([p[1] for p in pool]),z=np.array([p[0] for p in pool]))
