from seed import *
from tree import *
from freeze import select
def run():
 X,y,B=data()
 B=B.astype('f')
 paths=['seeds.npy','family917.npy','evo917.npy','polish920.npy','expanded.npy']
 initial=select(paths)
 s=np.frombuffer(initial[-1],np.uint8,offset=1).astype('i')-32
 top=initial[0]
 master=s.copy();np.save('comb',master)
 rng=np.random.default_rng(983)
 d=len(s)
 n=len(y)
 t0=time.time()
 candidates=[master.copy()]
 for i in range(21):
    if i%5==0:s=master.copy()
    ids=rng.choice(n,10000,replace=False)
    h,g=core(X[ids],y[ids],B[s],rng,rng.uniform(.55,1.0))
    if rng.random()<.65:
        lam=10**rng.uniform(-1.95,.3)
        P=np.linalg.inv(np.eye(d*10)+h/lam)
        h=h@P
        g=P@g.ravel()
    prop=[]
    for j in range(3):
        prop.append(proposals(s,B,h*rng.uniform(.53,1.03),g,rng,num=22,width=240,depth=9,keep=64,noise=rng.uniform(.0001,.0026)))
    pool=np.unique(np.vstack([s,master,*prop]),axis=0)
    m=stat(X,y,s[None],B).ravel()
    pr=.06+np.exp(-(m/rng.uniform(.08,.19))**2)
    pr/=pr.sum()
    ids=rng.choice(n,2200,p=pr)
    def screen(ids,pool,prob,t):
        f=X[ids];g=y[ids]
        chunk=[]
        for k in range(0,len(pool),64):
            m=stat(f,g,pool[k:k+64],B)
            chunk.append((((.2*(m>0)+np.tanh(m/t))/prob[:,None])).mean(0))
        return np.concatenate(chunk)
    h=screen(ids,pool,pr[ids]*n,rng.uniform(.06,.14))
    pool=pool[h.argsort()[-90:]]
    ids=rng.choice(n,9600,replace=False)
    h=screen(ids,pool,np.ones(len(ids)),rng.uniform(.065,.16))
    pool=pool[h.argsort()[-15:]]
    m=stat(X,y,pool,B)
    r=(m>0).sum(0)+.45*(m[50000:]>0).sum(0)+.27*np.tanh(m/.12).sum(0)+.17*np.tanh(m/.05).sum(0)
    z=r.argmax()
    if r[z]>top+.01:
        top=r[z]
        master=pool[z].copy()
        np.save('comb',master)
        candidates.append(master)
        print(i,'improved',top,stats(X,y,B,master),flush=True)
    if i%5==0:print(i,round(time.time()-t0,1),round(top,1),flush=True)
    s=pool[(r+rng.gumbel(size=len(r))*rng.uniform(8,32)).argmax()].copy()
 np.save('combs',candidates)
if __name__=='__main__':run()
