"""Автономная панель с числовыми данными и кодами аэропортов."""
from prepare import OUT,ROOT
import pandas as pd
import json


def build():
    k=pd.read_parquet(OUT/'routes.parquet')
    x=pd.read_parquet(OUT/'panel.parquet')
    x['i']=x.pair.map(dict(zip(k.pair,k.index)))
    groups={int(year):g[['i','month','p','s','f']].values.tolist() for year,g in x.groupby('year')}
    keys=k[['origin','airport','iso','dest','region','tag']].values.tolist()
    template=(ROOT/'view.html').read_text(encoding='utf8')
    data=json.dumps([keys,groups],separators=(',',':')).replace('<',r'\u003c')
    (ROOT/'Dashboard.html').write_text(template.replace('/*DATA*/null',data),encoding='utf8')


if __name__=='__main__':
    build()

