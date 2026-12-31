from seed import *
import ctypes as ct
ev=ct.CDLL(str(Path('evo.dll').absolute())).evolve
ev.argtypes=[ct.c_int]*6+[ct.c_void_p]*5+[ct.c_float]*5
ev.restype=None
def breed(x,y,c,start,seed,steps,w,margin,cap,bias,heat,share):
 n,d=x.shape
 assert n%8==0
 a=x.T.copy().astype('f');b=c.copy().astype('f');t=y.astype('i')
 s=np.ascontiguousarray(start,dtype='i')
 r=w.astype('f')
 ev(d,len(c),n,steps,seed,len(s),s.ctypes.data,b.ctypes.data,a.ctypes.data,t.ctypes.data,r.ctypes.data,margin,cap*margin,bias,heat,share)
 return s.copy()
def margins(x,y,c,s):
    a=x@c[s].astype('f')
    p=a[np.arange(len(y)),y]
    a[np.arange(len(y)),y]=-1e4
    return p-a.max(1)
def search(seed,filename,steps,iterations=30,size=48,scale=1.0):
    x,y,c=data()
    T=time.monotonic()
    rng=np.random.default_rng(seed)
    ini=np.load(filename)
    ini=ini[np.argsort([-quality(x,y,c,s) for s in ini])]
    best=-1
    pop=ini[np.arange(size)%len(ini)]
    for i in range(iterations+1):
        if i:
            t=i/iterations
            margin=(.155*(1-t)+.041*t)*scale
            cap=1.23+1.40*(1-t)
            num=[1304,2304,3600,5600,8000][min(4,int(t*5))]
            m=np.mean([margins(x,y,c,s) for s in pop[:3]],0)
            prob=.035+np.exp(-.5*(m/(margin*.64+.052))**2)
            prob/=prob.sum()
            ids=rng.choice(len(y),size=num,p=prob)
            wt=1./(len(y)*prob[ids])
            pop=breed(x[ids],y[ids],c,pop,seed*200+i,int(steps/(1+1.6*t)),wt,margin,cap,.15-.06*t,.004*(1-t),.53)
        if i==0 or i%3==0 or i==iterations:
            for s in pop[:12]:
                val=quality(x,y,c,s)
                if val>best:
                    best=val
                    bst=s.copy()
                    np.save('evo'+str(seed),bst)
                    print(seed,i,round(time.monotonic()-T,1),round(best,2),stats(x,y,c,s),bytes((s+32).astype('u1')),flush=True)
            np.save('family'+str(seed),np.vstack([bst,pop[:15]]))
            print('time',i,round(time.monotonic()-T,1),flush=True)
        pop[-1]=bst
        if i%3==0:pop[-2]=ini[rng.integers(min(len(ini),6))]
if __name__=='__main__':search(917,'seeds.npy',52000,32,48,1.)
