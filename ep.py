import os,time,sys,gzip
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
def fit(X,y,reg=1.8e-6):
 z=np.eye(10,dtype='f')[y]
 def fg(w):
  u=w.reshape(-1,10).astype('f')
  L=X@u
  L-=L.max(axis=1,keepdims=True)
  P=np.exp(L)
  S=P.sum(axis=1,keepdims=True)
  return (np.log(S).sum()-(L*z).sum())/len(X)+.5*reg*w@w,((X.T@(P/S-z))/len(X)).ravel().astype(float)+reg*w
 return minimize(fg,np.zeros(X.shape[1]*10),jac=True,method='L-BFGS-B',options=dict(maxiter=140)).x.reshape(-1,10)
def hess(X,y,w):
 n=len(X);d=len(w)
 p=softmax(X@w.astype('f'),1)
 H=np.empty((d,10,d,10),'f')
 for i in range(10):
  for j in range(i+1):
   H[:,i,:,j]=H[:,j,:,i]=X.T@(X*(p[:,i]*((i==j)-p[:,j]))[:,None])/n
 return H.reshape(d*10,-1).astype(float)
def acc(X,y,U):
 p=X@U.astype('f')
 hit=p.argmax(1)==y
 ce=(logsumexp(p,axis=1)-p[np.arange(len(p)),y]).mean()
 return np.round([hit[:50000].mean()*100,hit[50000:].mean()*100,ce],5)
