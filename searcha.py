import numpy as np
import numba as nb,sys,time
@nb.njit(cache=True,fastmath=True)
def anneal(H,linear,C,start,T,steps,seed):
 np.random.seed(seed)
 d=start.size
 m,k=C.shape
 field=(H@C[start].ravel()+linear).reshape(d,k)
 best=start.copy()
 s=start.copy()
 bestloss=0.
 loss=0.
 table=np.empty((d,m),np.float64)
 for i in range(d):
  for a in range(m):
   t=0.
   for j in range(k):
    for l in range(k):
     t+=H[i*k+j,i*k+l]*C[a,j]*C[a,l]
   table[i,a]=t*.5
 cost=np.empty(m)
 buf=np.empty(k)
 order=np.arange(d)
 for it in range(steps):
  np.random.shuffle(order)
  inv=1./(T*(.01**(it/steps))+1e-10)
  for i in order:
   old=s[i]
   for j in range(k):
    w=field[i,j]
    for l in range(k):
     w-=H[i*k+j,i*k+l]*C[old,l]
    buf[j]=w
   v=1e20
   for a in range(m):
    w=table[i,a]
    for j in range(k):
     w+=buf[j]*C[a,j]
    cost[a]=w
    if w<v:v=w
   pick=old
   vmax=1e20
   for a in range(m):
    t=(cost[a]-v)*inv
    if t<16:
     w=-np.log(np.random.random())*np.exp(t)
     if w<vmax:
      pick=a
      vmax=w
   if pick!=old:
    loss+=cost[pick]-cost[old]
    s[i]=pick
    for j in range(k):
     delta=C[pick,j]-C[old,j]
     for a in range(d*k):
      field.flat[a]+=H[i*k+j,a]*delta
    if loss<bestloss:
     bestloss=loss
     best[:]=s
 return best
