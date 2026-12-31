"""Verify immutable code, run the public interpreter, then read the official labels.
Usage: python verify.py path/to/interpreter path/to/model --cache path/to/data
"""
from pathlib import Path
from urllib.request import urlopen
import argparse,gzip,hashlib,json,subprocess,time,struct
SHA={
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "qmnist-test-images-idx3-ubyte.gz": "43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375",
    "qmnist-test-labels-idx2-int.gz": "9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06",
}
def sha(b):return hashlib.sha256(b).hexdigest()
def fetch(cache,name):
    path=cache/name
    if not path.exists():
        base=('https://raw.githubusercontent.com/facebookresearch/qmnist/master/' if name.startswith('qmnist') else 'https://storage.googleapis.com/cvdf-datasets/mnist/')
        with urlopen(base+name,timeout=120) as r:b=r.read()
        if sha(b)!=SHA[name]:raise ValueError('Unexpected data')
        cache.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b)
    b=path.read_bytes()
    if sha(b)!=SHA[name]:raise ValueError(name)
    return gzip.decompress(b)
def score(args):
    mode=args.split
    src=args.model.read_bytes()
    lock=json.loads(args.manifest.read_text('utf8'))
    if sha(src)!=lock[args.model.name]:raise ValueError('Unrecognized model hash')
    print('model',args.model.name,len(src),'bytes',sha(src),flush=True)
    prefix={'extra':'qmnist-test','train':'train','test':'t10k'}[mode]
    x=fetch(args.cache,prefix+'-images-idx3-ubyte.gz')[16:]
    if mode=='extra':x=x[784*10000:]
    n={'test':10000,'train':60000,'extra':50000}[mode]
    assert len(x)==784*n
    start=time.monotonic()
    command=[str(args.interpreter.resolve())]
    if args.model.suffix=='.lm':command.append('--batch')
    command.append(str(args.model.resolve()))
    proc=subprocess.run(command,input=x,stdout=subprocess.PIPE,check=True)
    out=bytes(map(int,proc.stdout.splitlines()))
    if len(out)!=n or max(out)>9:raise ValueError('Invalid prediction stream')
    if mode=='extra':
        y=fetch(args.cache,prefix+'-labels-idx2-int.gz')[12+320000:]
        y=bytes(a[0] for a in struct.iter_unpack('>i28x',y))
    else:y=fetch(args.cache,prefix+'-labels-idx1-ubyte.gz')[8:]
    assert len(y)==n
    hits=sum(a==b for a,b in zip(out,y))
    rec=dict(source=args.model.name,bytes=len(src),sha256=sha(src),split=mode,correct=hits,total=n,percent=round(100*hits/n,6),predictions_sha256=sha(out))
    print(mode,hits,n,rec['percent'],'%',round(time.monotonic()-start,2),'s',flush=True)
    if args.out:
        args.out.write_text(json.dumps(rec,indent=2)+'\n','utf8')
        args.out.with_suffix('.pred').write_bytes(out)
    return rec
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('interpreter',type=Path)
    ap.add_argument('model',type=Path)
    ap.add_argument('--cache',type=Path,default=Path('data'))
    ap.add_argument('--manifest',type=Path,default=Path('frozen.json'))
    ap.add_argument('--out',type=Path)
    ap.add_argument('--split',choices=('test','extra','train'),default='test')
    score(ap.parse_args())
