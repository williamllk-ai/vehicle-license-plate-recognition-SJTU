"""Download the public model bundle and reproducible course-project samples."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def fetch(item):
    url, target = item
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urlopen(url, timeout=120) as response:
            data = response.read()
        temporary = target.with_suffix(target.suffix + '.part')
        temporary.write_bytes(data)
        temporary.replace(target)
    return target


def main():
    jobs = []
    tree_path = ROOT / '.build/ccpd-small-tree.json'
    fetch(('https://api.github.com/repos/1gubigu/ccpd/git/trees/main?recursive=1', tree_path))
    tree = json.loads(tree_path.read_text('utf-8'))['tree']
    for entry in tree:
        name = entry['path']
        if name.endswith('.jpg'):
            jobs.append(('https://raw.githubusercontent.com/1gubigu/ccpd/main/' + quote(name),
                         ROOT / 'samples/ccpd' / name))
    source = 'https://raw.githubusercontent.com/we0091234/Chinese_license_plate_detection_recognition/main/'
    for name in ['single_blue.jpg', 'single_green.jpg', 'single_yellow.jpg', 'double_yellow.jpg',
                 'police.jpg', 'xue.jpg', 'shi_lin_guan.jpg', 'moto.png']:
        jobs.append((source + 'imgs/' + name, ROOT / 'samples/special' / name))
    jobs.extend([
        ('https://raw.githubusercontent.com/szad670401/HyperLPR/master/LICENSE', ROOT / 'assets/licenses/HyperLPR.txt'),
        ('https://raw.githubusercontent.com/detectRecog/CCPD/master/LICENSE', ROOT / 'assets/licenses/CCPD.txt'),
        (source + 'LICENSE', ROOT / 'assets/licenses/Chinese-LPR-samples.txt'),
        (source + 'fonts/platech.ttf', ROOT / 'assets/fonts/platech.ttf'),
    ])
    with ThreadPoolExecutor(max_workers=8) as executor:
        for target in executor.map(fetch, jobs):
            print(target.relative_to(ROOT), flush=True)
    archive = ROOT / '.build/models.zip'
    fetch(('http://hyperlpr.tunm.top/raw/20230229.zip', archive))
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if name.endswith('.onnx'):
                target = ROOT / 'assets/models' / Path(name).name
                target.write_bytes(bundle.read(name))


if __name__ == '__main__':
    main()
