from ep import *
from searcha import anneal
def data():
    x=np.load('F.npy')
    y=np.frombuffer(gzip.open('train-labels-idx1-ubyte.gz').read(),np.uint8,offset=8)
    key=np.arange(32,127,dtype='i8')
    assert len(x)==len(y)==60000
    c=-((key[:,None]**np.arange(11,21)).astype('d'))/2**63
    return (x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-9)).astype('f'),y,c-c.mean(1,keepdims=True)
def stats(X,y,c,s):
    L=X@c[s].astype('f')
    p=L[np.arange(len(y)),y]
    L[np.arange(len(y)),y]=-1e4
    m=p-L.max(1)
    return np.array([(m>0).sum(),(m[50000:]>0).sum(), np.tanh(m/.12).sum(),np.tanh(m/.05).sum()])
def quality(X,y,c,s):
    return stats(X,y,c,s)@np.array([1,.35,.2,.18])
def seed(n=60):
    X,y,c=data()
    T=time.time()
    rng=np.random.default_rng(610)
    pool=[]
    for g,reg in enumerate([5e-6,8e-7,24e-6]):
        w=fit(X[:50000],y[:50000],reg)
        H=hess(X[:25000],y[:25000],w*.76)
        print('continuous',reg,acc(X,y,w),w.std(),flush=True)
        H+=np.kron(X[:25000].T@X[:25000]/25000,np.eye(10)-.1)*.0003
        eig,V=np.linalg.eigh(H)
        q=eig.clip(0.)
        levels=[np.ascontiguousarray((V*(q/(1+q/r)))@V.T) for r in [.000018,.000072,.00025,.0009,.0038,.02]]
        for j in range(n//3):
            B=c*w.std()*rng.uniform(1.27,2.10)
            s=((w[:,None]-B)**2).sum(-1).argmin(1)
            for i,h in enumerate(levels):
                t=np.median(h.diagonal())*B.var()*(4 if not i else 1.25)
                s=anneal(h,-h@w.ravel(),B,s,t,110,rng.integers(1<<30))
            pool.append(s.copy())
            r=stats(X,y,c,s)
            print(g,j,round(time.time()-T,2),r[:2],flush=True)
            np.save('seeds',pool)
if __name__=='__main__':seed(30)
