"""Проверка ключей и итогов независимо от отображения в дашборде."""
from study import *

def check():
    x=pd.read_parquet(OUT/'panel.parquet')
    k=pd.read_parquet(OUT/'routes.parquet')
    assert x.lf.between(0,100).all() and (x.f>0).all() and (x.s>0).all()
    assert k.pair.is_unique and set(x.pair)==set(k.pair)
    assert not x.duplicated(['pair','ym']).any()
    assert np.allclose(x.lf,x.p/x.s*100)
    a=totals(x,'year')
    assert np.allclose(a.lf,a.p.astype('int64')/a.s*100)
    p=pd.read_parquet(OUT/'predictions.parquet')
    t=examples(x,k,2024)
    assert t[['pair','month']].equals(p[['pair','month']])
    assert np.allclose(p.lag12,t.lag) and np.allclose(p.lf,t.lf)
    scores=pd.read_csv(OUT/'scores.csv').set_index('model')
    for m in scores.index:
        assert np.isclose(scores.loc[m,'MAE'],(p[m]-p.lf).abs().mean())
    full=contrasts(x,2024)
    assert np.isclose(full.delta.mean(),pd.read_csv(OUT/'season.csv').iloc[-1]['mean'])
    print('Проверены ключи, загрузка, прогнозы и сезонные итоги.')
    common=pd.concat({y:contrasts(x,y).delta for y in [2019,2023,2024]},axis=1).dropna()
    print('Постоянный состав',len(common),common.mean())
    d=full.join(k.set_index('pair').origin)
    blocks=d.groupby('origin').delta.agg(['sum','size']).to_numpy()
    rng=np.random.default_rng(42)
    draws=blocks[rng.integers(len(blocks),size=(2000,len(blocks)))].sum(axis=1)
    print('Интервал по странам вылета',np.quantile(draws[:,0]/draws[:,1],[.025,.975]))
    print('Диапазон поочерёдного исключения стран',pd.Series(
        [d[d.origin!=o].delta.mean() for o in d.origin.unique()]).agg(['min','max']))
    print('Геометрические средние',np.exp(np.log(full[['p','f','capacity','load']]).mean()))
    print('Суммы за 2024 г.',a.loc[2024])
    print('Контрольный маршрут',full.loc['DE_EDDF_US_KJFK'])
    return common

if __name__=='__main__':
    check()

