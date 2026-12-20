"""Обновление открытых данных. При повторном запуске используйте --refresh."""
import gzip
import json
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
COUNTRIES = 'at be bg hr cy dk ee fi fr de el hu ie it lv lt lu mt nl pl pt ro sk si es se ch no is'.split()
WB = 'https://api.worldbank.org/v2/country'
EU = 'https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/avia_par_'
URLS = {c+'.tsv.gz': EU+c+'?format=TSV&compressed=true' for c in COUNTRIES}
URLS['geo.xml'] = WB+'?per_page=400'
URLS['land.xml'] = WB+'/all/indicator/AG.LND.TOTL.K2?date=2019&per_page=400'
URLS['book.zip'] = 'https://codeload.github.com/factbook/factbook.json/zip/refs/heads/master'
for name, code in [('pax','PSGR'),('dep','DPRT'),('cargo','GOOD.MT.K1')]:
    URLS[name+'.json'] = WB+'/all/indicator/IS.AIR.'+code+'?date=2015:2025&format=json&per_page=10000'


def check(path, name):
    if name.endswith('.gz'):
        with gzip.open(path) as f:
            assert b'airp_pr' in f.readline()
            while f.read(1024**2):
                pass
    elif name.endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
    elif name.endswith('.xml'):
        assert ET.parse(path).getroot().get('pages') == '1'
    else:
        assert json.loads(path.read_bytes())[0]['pages'] == 1


def fetch(name):
    target = DATA / name
    if target.exists() and '--refresh' not in sys.argv:
        return
    temp = target.with_suffix('.partial')
    for attempt in range(3):
        try:
            r = requests.get(URLS[name], timeout=150)
            r.raise_for_status()
            temp.write_bytes(r.content)
            check(temp, name)
            temp.replace(target)
            print(name, target.stat().st_size, flush=True)
            return
        except Exception as exc:
            print(name, str(exc)[:150], flush=True)
            time.sleep(3 * (attempt+1))
    raise RuntimeError(name)


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, URLS))


