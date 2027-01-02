"""Fetch only the requested public reference and data files and check every digest."""
import hashlib
from pathlib import Path
import sys
import urllib.request

raster = 'https://raw.githubusercontent.com/Kane1440/ByteDigits/45a77441dcbe77cc1c513e3674765621cbca5935/research/ring/raster.py'
mnist = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
qm = 'https://raw.githubusercontent.com/facebookresearch/qmnist/master/'
splits = {
    'test': [
        (mnist, 't10k-images-idx3-ubyte.gz', '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6'),
        (mnist, 't10k-labels-idx1-ubyte.gz', 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6')],
    'train': [
        (mnist, 'train-images-idx3-ubyte.gz', '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609'),
        (mnist, 'train-labels-idx1-ubyte.gz', '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c')],
    'qmnist': [
        (qm, 'qmnist-test-images-idx3-ubyte.gz', '43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375'),
        (qm, 'qmnist-test-labels-idx2-int.gz', '9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06')]
}

def checked(path, url, expected):
    if path.exists():
        b = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=90) as r:
            b = r.read()
    if hashlib.sha256(b).hexdigest() != expected:
        raise ValueError(f'Unexpected SHA-256 for {path}')
    if not path.exists():
        path.write_bytes(b)
    print('Verified', path)

if __name__ == '__main__':
    checked(Path('raster.py'), raster, '4a09ad6767159c7491d02edad42842a9c847756ea1ec927d9370cdf803ed01b1')
    Path('data').mkdir(exist_ok=True)
    for split in sys.argv[1:] or ['test']:
        for base, filename, digest in splits[split]:
            checked(Path('data') / filename, base + filename, digest)
