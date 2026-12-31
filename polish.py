from seed import *
import ctypes as ct
fn=ct.CDLL(str(Path('score.dll').absolute())).score
fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*7+[ct.c_float]*3
fn.restype=None
def best(s,seed,iterations=15):
    X,y,c=data()
    rng=np.random.default_rng(seed)
    t0=time.monotonic()
    Q=c.astype('f')
    s=s.astype('i')
    def margin(s):
        L=X@Q[s]
        p=L[np.arange(len(y)),y]
        L[np.arange(len(y)),y]=-100.
        return p-L.max(1)
    def vals(ids,A,mg=.065,b=.5,w=.34,k=.21):
        n=len(ids)
        assert n%8==0
        xt=X[ids].T.copy().astype('f'); V=np.where(ids>=50000,1.+k,1.).astype('f')
        out=np.empty(len(A),'f');yt=y[ids].astype('i')
        Z=A.astype('i').copy()
        fn(n,len(A),s.ctypes.data,Z.ctypes.data,xt.ctypes.data,Q.ctypes.data,yt.ctypes.data,V.ctypes.data,out.ctypes.data,mg,b,w)
        return out
    keep=s.copy()
    bestval=-1
    for j in range(iterations):
        if j%4==0:s=keep.copy()
        m=margin(s)
        print(j,round(time.monotonic()-t0,1),stats(X,y,c,s)[:2],flush=True)
        A=np.zeros((47*95,6),'i');A[:,0]=np.repeat(np.arange(47),95);A[:,3]=np.tile(np.arange(95),47);A[:,4:]=s[0]
        A=A[A[:,3]!=s[A[:,0]]]
        active=np.argsort(abs(m))[:13200]
        mg=rng.uniform(.033,.10);b=rng.uniform(.0,.85);w=rng.uniform(.02,.5)
        v=vals(active,A,mg,b,w)
        r=A[np.argsort(-v)[:143]]
        a,d=np.triu_indices(len(r),1)
        pair=r[a].copy();pair[:,1]=r[d,0];pair[:,4]=r[d,3]
        pair=pair[pair[:,0]!=pair[:,1]]
        u=vals(active[:8400],pair,mg,b,w)
        r2=pair[np.argsort(-u)[:110]]
        a,d=np.divmod(np.arange(len(r2)*100),100)
        triple=r2[a].copy();triple[:,2]=r[d,0];triple[:,5]=r[d,3]
        triple=triple[(triple[:,0]!=triple[:,2])&(triple[:,1]!=triple[:,2])]
        u=vals(active[:8000],triple,mg,b,w)
        r3=triple[np.argsort(-u)[:118]]
        allm=np.vstack(([0,0,0,s[0],s[0],s[0]],r,r2,r3))
        cost=vals(np.arange(len(y)),allm,.066,.43,.22,.31)
        a=cost.argmax()
        def change(mut):
            p=s.copy()
            for k in range(3):
                if mut[3+k]!=s[mut[k]]:p[mut[k]]=mut[3+k]
            return p
        if cost[a]>bestval:
            bestval=cost[a];keep=change(allm[a])
            np.save(f'polish{seed}',keep)
            print('best',j,bestval,stats(X,y,c,keep),bytes((keep+32).astype('u1')),flush=True)
        z=(cost+rng.gumbel(size=len(cost))*rng.uniform(8,27)).argmax()
        s=change(allm[z])
if __name__=='__main__':best(np.load('evo917.npy'),920,12)
