"""Fetch a fixed sample of the public CCPD2019 mirror without the full archive."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import json
import time

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'data/images'
INDEX = ROOT / 'data/source.json'
DATASET = 'JorgeLlorente/CCPD-Dataset'
REV = 'df6ea44c21ed22e53eeb6ac6599be171e54e9abd'
OFFSETS = (0, 1100, 3200, 7500, 13000, 18000, 25000, 32000, 40000, 47000, 58000, 68000)


def read(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=25) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def fetch_page(offset):
    params = urlencode(dict(dataset=DATASET, config='default', split='train', offset=offset, length=100))
    rows = json.loads(read('https://datasets-server.huggingface.co/rows?' + params))['rows']
    return rows


def fetch_image(record):
    item = record['row']
    key = item['__key__']
    if not key.startswith('CCPD2019/') or len(Path(key).name.split('-')) != 7:
        return None
    if '@' + REV + '/' not in item['__url__']:
        raise ValueError('Unexpected dataset revision')
    target = DEST / f"{record['row_idx']}.jpg"
    if not target.exists():
        contents = read(item['jpg']['src'])
        if contents[:2] != b'\xff\xd8':
            raise ValueError(f'Expected a JPEG for {key}')
        target.write_bytes(contents)
    return dict(index=record['row_idx'], key=key, origin=item['__url__'])


if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for page in pool.map(fetch_page, OFFSETS) for row in page]
    with ThreadPoolExecutor(max_workers=16) as pool:
        records = [item for item in pool.map(fetch_image, rows) if item is not None]
    INDEX.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Downloaded {len(records)} annotated source images.')
