import numpy as np,ctypes as c,sys,gzip,hashlib,time
from pathlib import Path
def data():
  fpath=Path("train-images-idx3-ubyte.gz")
  assert hashlib.sha256(fpath.read_bytes()).hexdigest()=='440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609'
  x=np.frombuffer(gzip.open(fpath).read(),np.uint8,offset=16).reshape(-1,784)
  return x
if __name__=='__main__':
  x=data()
  f=np.empty((len(x),47),'f')
  dll=c.CDLL(str(Path('bridge.dll').absolute()))
  dll.extract.argtypes=[c.c_void_p,c.c_void_p,c.c_int]
  dll.extract.restype=None
  print('extracting',flush=True)
  t=time.monotonic()
  dll.extract(x.ctypes.data, f.ctypes.data, len(x))
  print('time',time.monotonic()-t,flush=True)
  np.save('F',f)
  print('features',f.shape,flush=True)
