from seed import *
def run():
    X,y,c=data()
    T=time.time()
    top=-1
    pool=[]
    random=np.random.default_rng(294)
    for block,reg in enumerate([6e-6,3.2e-6,1.1e-5]):
        w=fit(X[:50000],y[:50000],reg)
        H=hess(X[:25000],y[:25000],w*.72)
        H+=np.kron(X[:25000].T@X[:25000]/25000,np.eye(10)-.1)*.00039
        eig,V=np.linalg.eigh(H)
        q=eig.clip(0.)
        HH=[np.ascontiguousarray((V*(q/(1+q/r)))@V.T) for r in [.000008,.000028,.000089,.00026,.0009,.0038,.02]]
        for i in range(76):
            B=c*w.std()*random.uniform(1.09,1.69)
            s=((w[:,None]-B)**2).sum(-1).argmin(1)
            for j,h in enumerate(HH):
                t=np.median(h.diagonal())*B.var()*(3 if not j else 1.07)
                s=anneal(h,-h@w.ravel(),B,s,t,95,random.integers(1<<30))
            pool.append(s.copy())
            a=stats(X,y,c,s)
            value=quality(X,y,c,s)
            if value>top:
                top=value
                print('best',len(pool),round(time.time()-T,2),round(top,1),a,flush=True)
            if i%10==0 or i==75:
                np.save('expanded',pool)
                print('pool',len(pool),round(time.time()-T,2),flush=True)
if __name__=='__main__':run()
