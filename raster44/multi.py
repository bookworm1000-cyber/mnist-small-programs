from search import *
def run():
 f=np.fromfile('grid.f32','f').reshape(-1,30)
 y=train()[1]
 opts=[]
 for a in [0,1,2,3,4,5,6,8,9,10,11,12,13]:
    dr=(a,7,14)
    x=norm(project(f,dr))
    ww=init(x,y,seed=42+a,n=12,steps=440)
    best=max(measure(x,y,w) for w in ww)
    z=np.array([stat(x,y,w) for w in ww])
    sc=z@[.27,.34,.11,.12,.16]
    log(dr,best,round(sc.max(),5),z.max(0))
    opts.append((sc.max(),dr,ww))
 for i,(_,dr,ww) in enumerate(sorted(opts,reverse=True)[:4]):
    x=norm(project(f,dr))
    log('selected',dr)
    pool=fit(x,y,ww,99+i,300)
    for z,w in pool[:3]:log('top',dr,z,pack(cfgs[0],dr,w).hex())
    np.savez('ref'+str(i)+'.npz',drops=np.array(dr),w=np.array([p[1] for p in pool]),z=np.array([p[0] for p in pool]))
if __name__=='__main__':run()
