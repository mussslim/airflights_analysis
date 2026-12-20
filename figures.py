"""Подписи и единицы измерения совпадают с пояснительной запиской."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from study import OUT,totals,pd,np

def build():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd4da',
        'axes.labelcolor':'#15354b','xtick.color':'#15354b','ytick.color':'#15354b'})
    blue,green,rust='#274f75','#007c76','#b5502d'
    def axes(title):
        fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d9e3ea')
        ax.set_ylabel(title)
        ax.tick_params(length=0,pad=6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
        return ax
    def save(name):
        plt.savefig(OUT/(name+'.png'),dpi=200)
        plt.close()
    w=pd.read_csv(OUT/'annual.csv').query("code=='WLD' and year<=2023").set_index('year').sort_index()
    ax=axes('Индекс, 2019 г. = 100')
    for key,label,c in zip(['pax','dep','cargo'],['Пассажиры','Вылеты','Грузооборот'],[green,blue,rust]):
        ax.plot(w.index,100*w[key]/w.loc[2019,key],marker='o',label=label,color=c,lw=2)
    ax.legend(ncol=3,loc='lower left',frameon=False)
    ax.set_ylim(20,113)
    ax.set_xticks(w.index)
    save('world')
    x=pd.read_parquet(OUT/'panel.parquet')
    months='Янв Фев Мар Апр Май Июн Июл Авг Сен Окт Ноя Дек'.split()
    ax=axes('Загрузка, %')
    for y,c in [(2019,blue),(2020,rust),(2024,green)]:
        m=totals(x[x.year==y],'month')
        ax.plot(m.index,m.lf,color=c,marker='o',lw=2,label=str(y))
    ax.set_xticks(range(1,13),months)
    ax.legend(ncol=3,frameon=False,loc='lower right')
    ax.set_ylim(0,100)
    save('monthly')
    a=pd.read_csv(OUT/'season.csv')
    ax=axes('Разность, п. п.')
    cols=[green if v>0 else rust for v in a['mean']]
    ax.bar(a.year,a['mean'],color=cols,width=.65)
    ax.axhline(0,color=blue,lw=1)
    for y,v in zip(a.year,a['mean']):
        ax.text(y,v+(0.6 if v>0 else -2),f'{v:.2f}'.replace('.',','),ha='center')
    ax.set_ylim(-17,18)
    ax.set_xticks(a.year)
    save('delta')
    d=pd.read_csv(OUT/'paired.csv')
    ax=axes('Направления, ед.')
    ax.hist(d.delta,bins=np.arange(-60,85,2),color=blue,edgecolor='white')
    ax.axvline(0,color=rust,lw=1.6,label='Равная загрузка')
    ax.axvline(d.delta.median(),color=green,lw=2,ls='--',label='Медиана')
    ax.set_xlabel('Разница между летом и зимой, п. п.')
    ax.legend(frameon=False)
    save('hist')
    ax=axes('Средняя абсолютная ошибка, п. п.')
    p=pd.read_parquet(OUT/'predictions.parquet')
    for name,label,c in [('year','За год',rust),('lag12','Тот же месяц',green),('full','Бустинг',blue)]:
        e=(p.lf-p[name]).abs().groupby(p.month).mean()
        ax.plot(e.index,e,marker='o',lw=2,color=c,label=label)
    ax.set_xticks(range(1,13),months)
    ax.set_ylim(2,9)
    ax.legend(frameon=False,ncol=3,loc='lower center')
    save('errors')

if __name__=='__main__':
    build()

