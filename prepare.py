"""Получение панели «направление × месяц» из месячных отправлений."""
import gzip
import html
import json
import re
from time import perf_counter
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz
from download import DATA, ROOT, COUNTRIES

OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
MEASURES = {'PAS_BRD_DEP':'p','ST_PAS_DEP':'s','CAF_PAS_DEP':'f'}
ISO = {'EL':'GR','UK':'GB','XK':'XK','KV':'XK'}


def routes(path):
    """Читаем по строке. Не разворачиваем годы и кварталы в память."""
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8-sig') as file:
        dates = next(file).strip().split('\t')
        take = {j:int(t.strip().replace('-','')) for j,t in enumerate(dates)
                if re.fullmatch('201[789]-[01][0-9]|202[0-4]-[01][0-9]', t.strip())}
        assert len(take) == 96
        for line in file:
            if not line.startswith('M,'):
                continue
            fields = line.split('\t')
            freq, unit, metric, pair = fields[0].split(',')
            if metric not in MEASURES:
                continue
            for j, ym in take.items():
                value = fields[j].split()
                if value and value[0] != ':':
                    rows.append((pair, ym, MEASURES[metric], int(value[0]), len(value)>1))
    raw = pd.DataFrame(rows,columns=['pair','ym','metric','value','flag'])
    wide = raw.pivot(index=['pair','ym'],columns='metric',values='value').reindex(columns=['p','s','f'])
    stat = dict(cells=len(rows),flags=int(raw.flag.sum()),observed=len(wide),
                **{'missing_'+k:int(wide[k].isna().sum()) for k in wide})
    full = wide.dropna()
    valid = full.query('s > 0 and f > 0 and p >= 0')
    clean = valid[valid.p <= valid.s].astype('int32').reset_index()
    stat.update(complete=len(full),invalid=len(full)-len(valid),over=len(valid)-len(clean),kept=len(clean))
    return clean, stat


def xml():
    def get(row, key):
        return (row.findtext('{*}'+key) or '').strip()
    geo = pd.DataFrame([dict(iso=get(r,'iso2Code'),code=r.get('id'),name=get(r,'name'),
             region=r.find('{*}region').get('id'),income=r.find('{*}incomeLevel').get('id'),
             lon=get(r,'longitude'),lat=get(r,'latitude')) for r in ET.parse(DATA/'geo.xml').getroot()])
    land = {get(r,'countryiso3code'):get(r,'value') for r in ET.parse(DATA/'land.xml').getroot()}
    geo['area'] = geo.code.map(land)
    for k in ['lon','lat','area']:
        geo[k] = pd.to_numeric(geo[k],errors='coerce')
    return geo.query("region != 'NA'").copy()


def wdi():
    frames=[]
    for k in ['pax','dep','cargo']:
        rows = json.loads((DATA/(k+'.json')).read_bytes())[1]
        frames.append(pd.DataFrame([(r['countryiso3code'],r['country']['value'],int(r['date']),r['value'])
            for r in rows if r['countryiso3code']],columns=['code','country','year',k]).set_index(['code','country','year']))
    return pd.concat(frames,axis=1).reset_index()


def texts():
    docs=[]
    with ZipFile(DATA/'book.zip') as archive:
        for path in sorted(archive.namelist()):
            if not path.endswith('.json'):
                continue
            r = json.loads(archive.read(path))
            domain = r.get('Communications',{}).get('Internet country code',{}).get('text','')
            if path.endswith('/europe/fr.json'):
                domain = '.fr'
            match = re.match(r'\.([a-z]{2})\b',domain)
            text = r.get('Geography',{}).get('Climate',{}).get('text','')
            if match and text:
                iso = match[1].upper()
                text = ' '.join(html.unescape(re.sub('<[^>]+>',' ',text)).lower().split())
                docs.append([ISO.get(iso,iso),path.split('/')[1],path.split('/')[-1][:-5],text])
    d = pd.DataFrame(docs,columns=['iso','section','profile','climate'])
    d=d[~d.iso.duplicated(keep=False)].reset_index(drop=True)
    d['words']=d.climate.str.split().str.len()
    d['letters']=d.climate.str.count('[a-z]')
    d['tag']=np.select([d.climate.str.contains(r'\btropical\b'),d.climate.str.contains(r'\b(arid|desert)\b'.replace('(','(?:')),
                        d.climate.str.contains('temperate')],['T','D','M'],default='O')
    tf = TfidfVectorizer(stop_words='english',min_df=2,ngram_range=(1,2))
    mat = tf.fit_transform(d.climate)
    save_npz(OUT/'climate.npz',mat)
    (OUT/'terms.txt').write_text('\n'.join(tf.get_feature_names_out()),encoding='utf8')
    for word in ['tropical','dry','winter','summer','temperate']:
        d[word] = mat[:,tf.vocabulary_[word]].toarray().ravel() if word in tf.vocabulary_ else 0
    return d


def prepare():
    t = perf_counter()
    parts, audits = [], []
    for c in COUNTRIES:
        frame, stat = routes(DATA/(c+'.tsv.gz'))
        parts.append(frame)
        audits.append(dict(source=c,**stat))
    a = pd.DataFrame(audits)
    a.to_csv(OUT/'audit.csv',index=False)
    panel = pd.concat(parts,ignore_index=True)
    del parts
    assert not panel.duplicated(['pair','ym']).any()
    panel['year'] = panel.ym//100
    panel['month'] = panel.ym%100
    panel['lf'] = 100.0*panel.p/panel.s
    panel = panel[~panel.pair.str.endswith('_ZZZZ')].copy()
    keys = panel[['pair']].drop_duplicates().copy()
    keys[['origin','airport','iso','dest']] = keys.pair.str.split('_',expand=True)
    for k in ['origin','iso']:
        keys[k]=keys[k].replace(ISO)
    keys.loc[keys.iso=='AN','iso']=keys.loc[keys.iso=='AN','dest'].map(
        {'TNCM':'SX','TNCC':'CW','TNCB':'BQ'})
    t1 = perf_counter()
    geo, annual, docs = xml(), wdi(), texts()
    for name,d in [('geo',geo),('annual',annual),('texts',docs)]:
        d.to_csv(OUT/(name+'.csv'),index=False)
    # Исходный уровень отрасли до пандемии фиксирован для сравнений 2022–2024 гг.
    ref = geo.merge(annual.query('year==2019').drop(columns=['country','year']),on='code',how='left',validate='1:1')
    ref = ref.merge(docs.drop(columns='climate'),on='iso',how='left',validate='1:1')
    keys = keys.merge(ref,on='iso',how='left',validate='m:1')
    keys['region'] = keys.region.fillna('?')
    keys['tag'] = keys.tag.fillna('?')
    assert keys.pair.is_unique and keys.iso.notna().all()
    t2=perf_counter()
    keys.to_parquet(OUT/'routes.parquet',index=False)
    panel.to_parquet(OUT/'panel.parquet',compression='zstd',index=False)
    panel.to_csv(OUT/'panel.csv',index=False)
    times={'tsv_prep':t1-t,'references_join':t2-t1,'write':perf_counter()-t2}
    (OUT/'etl.json').write_text(json.dumps(times))
    print(a.sum(numeric_only=True), times)
    print(keys.shape,keys.isna().sum(),keys.loc[keys.region=='?','iso'].value_counts())


if __name__ == '__main__':
    prepare()


