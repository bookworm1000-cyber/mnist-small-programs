import ctypes as ct
from seed import *
br=ct.CDLL(str(Path('branch.dll').absolute())).branch
br.argtypes=[ct.c_int]*5+[ct.c_void_p]*4+[ct.c_float]
br.restype=ct.c_int
def proposals(s,B,H,G,rng,num=21,width=208,depth=10,keep=30,noise=.001):
 d=len(s)
 I=np.arange(d)
 D=(B[None]-B[s,None]).astype('f')
 A=H.astype('f').reshape(d,10,d,10)
 Q=(D*(G.astype('f').reshape(d,1,10)+.5*D@A[I,:,I,:])).sum(2)
 Q[I,s]=1e5
 T=Q.argsort(1)[:,:num]
 R,S=np.broadcast_arrays(I[:,None],T)
 S=S.ravel();R=R.ravel().astype('i')
 q=Q[R,S]
 delta=D[R,S]
 # sparse product by channel, then dense single GEMM
 v0=delta.reshape(d,num,10)@A.reshape(d,10,-1)
 P=(v0.reshape(-1,d,10).transpose(1,0,2)@delta.reshape(d,num,10).transpose(0,2,1)).transpose(1,0,2).reshape(len(q),len(q)).copy()
 out=np.full((depth*keep,depth),-1,'i')
 cnt=br(width,len(q),depth,keep,int(rng.integers(0,1<<30)),q.ctypes.data,P.ctypes.data,R.ctypes.data,out.ctypes.data,noise)
 can=np.tile(s,(cnt,1))
 x,y=np.where(out>=0)
 code=out[x,y]
 can[x,R[code]]=S[code]
 return can
def stat(X,Y,s,B):
 f=(X@B[s].transpose(1,0,2).reshape(X.shape[1],-1)).reshape(len(X),len(s),10)
 actual=f[np.arange(len(Y)),:,Y]
 f[np.arange(len(Y)),:,Y]=-1000
 return actual-f.max(2)
def core(X,Y,W,rng,alpha):
 # linearize robust loss with softened margins
 scale=rng.uniform(11.,22.)
 U=W*scale
 L=X@U
 L-=L.max(1,keepdims=True)
 P=np.exp(L)
 p=P/P.sum(1,keepdims=True)
 hit=p[np.arange(len(p)),Y]
 a=1.-alpha*(1-hit)
 G=(X.T@((p-np.eye(10,dtype='f')[Y])*a[:,None]))/len(Y)
 H=hess(X*(a**.5)[:,None],Y,U*rng.uniform(.68,1.))
 return H*scale**2,G*scale

