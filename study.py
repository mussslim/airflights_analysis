"""Эксперимент. Все входные признаки модели фиксируются до тестового года."""
import json
from time import perf_counter
from statistics import median
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
from prepare import OUT

SUM = ['p','s','f']


def totals(d, by):
    z=d.groupby(by,observed=True)[SUM].sum()
    z['lf']=100.0*z.p/z.s
    z['size_f']=z.s/z.f
    return z


def contrasts(d, year):
    a=d[d.year==year].copy()
    a=a[a.groupby('pair').month.transform('size')==12]
    summer=totals(a[a.month.isin([6,7,8])],'pair')
    winter=totals(a[a.month.isin([1,2,12])],'pair')
    day=91 if year%4==0 else 90
    z=pd.DataFrame({'delta':summer.lf-winter.lf,'winter':winter.lf,'summer':summer.lf,
                    'min_f':a.groupby('pair').f.min()})
    for col in SUM:
        z[col]=summer[col]/winter[col]*day/92
    z['capacity']=summer.size_f/winter.size_f
    z['load']=summer.lf/winter.lf
    z=z.replace([np.inf,-np.inf],np.nan)
    assert np.allclose(z.s,z.f*z.capacity)
    return z


def ci(values):
    rng=np.random.default_rng(42)
    a=np.asarray(values)
    draws=[rng.choice(a,len(a)).mean() for _ in range(2000)]
    return np.quantile(draws,[.025,.975])


def examples(panel,keys,year):
    hist=panel[panel.year==year-1]
    agg=totals(hist,'pair')
    agg['months']=hist.groupby('pair').size()
    agg=agg[agg.months==12][['lf','size_f','f']].add_prefix('annual_')
    old=hist[['pair','month','lf','s','f']].rename(columns={'lf':'lag','s':'seats','f':'flights'})
    cur=panel[panel.year==year][['pair','month','lf']].merge(old,on=['pair','month'],validate='1:1')
    b=cur.merge(agg,on='pair',validate='m:1').merge(keys,on='pair',validate='m:1')
    b['sin']=np.sin(2*np.pi*b.month/12)
    b['cos']=np.cos(2*np.pi*b.month/12)
    return b.sort_values(['pair','month']).reset_index(drop=True)


def evaluate(panel,keys):
    train,test=[examples(panel,keys,y) for y in (2023,2024)]
    base=['annual_lf','annual_size_f','annual_f']
    season=base+['lag','seats','flights','sin','cos']
    country=season+['lat','lon','area','pax','dep','cargo']
    rich=country+['tropical','dry','winter','summer','temperate']
    scores=[]
    preds=test[['pair','month','lf']].copy()
    def log(name,y,elapsed):
        e=y-test.lf
        preds[name]=y
        scores.append(dict(model=name,MAE=e.abs().mean(),RMSE=np.sqrt((e**2).mean()),
                           bias=e.mean(),seconds=elapsed))
    log('year',test.annual_lf,0)
    log('lag12',test.lag,0)
    for name,cols in [('ridge',rich),('basic',base),('season',season),('country',country),('full',rich)]:
        def fit():
            model=(make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=10))
                   if name=='ridge' else HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,
                      learning_rate=.08,early_stopping=False,random_state=42))
            return model.fit(train[cols],train.lf).predict(test[cols]).clip(0,100)
        times=[]
        for _ in range(3):
            start=perf_counter()
            y=fit()
            times.append(perf_counter()-start)
        log(name,y,median(times))
    s=pd.DataFrame(scores).set_index('model')
    s.to_csv(OUT/'scores.csv')
    preds.to_parquet(OUT/'predictions.parquet',index=False)
    print('train,test,pairs',len(train),len(test),test.pair.nunique())
    print(s)
    for v in ['lag12','season','full']:
        e=(preds.year-preds.lf).abs()-(preds[v]-preds.lf).abs()
        e=e.groupby(preds.pair).mean()
        print(v,'gain, CI',e.mean(),ci(e))
    return preds


def benchmark(panel,keys):
    idx=keys.set_index('pair').region
    def map_key():
        return panel.pair.map(idx)
    def join_key():
        return panel[['pair']].merge(keys[['pair','region']],on='pair',how='left',validate='m:1').region
    def grouped():
        return panel.groupby('ym')[SUM].sum()
    def pivot():
        return panel.pivot_table(index='ym',values=SUM,aggfunc='sum')[SUM]
    def vector():
        return 100.0*panel.p/panel.s
    def lists():
        return [100.0*p/s for p,s in zip(panel.p,panel.s)]
    assert map_key().reset_index(drop=True).equals(join_key())
    pd.testing.assert_frame_equal(grouped(),pivot())
    assert np.allclose(vector(),lists())
    timings={}
    for name,fn in [('csv',lambda:pd.read_csv(OUT/'panel.csv')),
                    ('parquet',lambda:pd.read_parquet(OUT/'panel.parquet')),
                    ('vector',vector),('lists',lists),('map',map_key),('merge',join_key),
                    ('groupby',grouped),('pivot',pivot)]:
        fn()
        times=[]
        for _ in range(5):
            t=perf_counter()
            data=fn()
            times.append((perf_counter()-t)*1000)
            del data
        timings[name]=times
    (OUT/'benchmark.json').write_text(json.dumps(timings))
    print(pd.DataFrame(timings).median())


def run():
    x=pd.read_parquet(OUT/'panel.parquet')
    k=pd.read_parquet(OUT/'routes.parquet')
    benchmark(x,k)
    print(totals(x,'year'))
    rows=[]
    for year in range(2017,2025):
        d=contrasts(x,year)
        rows.append([year,len(d),d.delta.mean(),d.delta.median(),(d.delta>0).mean(),*ci(d.delta)])
    tbl=pd.DataFrame(rows,columns=['year','n','mean','median','share','low','high'])
    print(tbl)
    tbl.to_csv(OUT/'season.csv',index=False)
    d=contrasts(x,2024).join(k.set_index('pair'),rsuffix='_word')
    print(d[['p','s','f','capacity','load','delta','winter','summer']].describe())
    print(d.groupby('region').delta.agg(['size','mean','median']))
    print(d.groupby('tag').delta.agg(['size','mean','median']))
    print('min30',d[d.min_f>=30].delta.agg(['size','mean']))
    print('no GR',d[d.origin!='GR'].delta.mean())
    print('log factors',np.log(d[['p','f','capacity','load']].dropna()).mean())
    print('origins',d.groupby('origin').delta.mean().describe())
    d.to_csv(OUT/'paired.csv')
    print(totals(x[x.year==2024],'month'))
    with threadpool_limits(limits=2):
        preds=evaluate(x,k)
    print('TAE',preds.iloc[:,3:].sub(preds.lf,axis=0).abs().groupby(preds.month).mean())


if __name__ == '__main__':
    run()


