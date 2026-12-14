"""Link notebook 01 to R13 decisions and verified holdout SHAP contributions."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
r=out/'inputs'
sys.path.insert(0,str(r))

root=out.parents[1]
x=pd.read_csv(root/'data/train.csv').dropna(subset=['purchase_date']).merge(
    pd.read_csv(root/'data/clientes.csv')[['customer_id','customer_since_year']],on='customer_id',how='left',validate='many_to_one')
dec=pd.read_csv(r/'decisoes.csv')
m=['V45','V69','V83','V87','H12']
runs=pd.read_csv(r/'manifest.csv')
ens=(runs.model+'_'+runs.method).tolist()
d=dec.merge(x,on=['ID','customer_id'],validate='one_to_one')
assert len(d)==len(dec) and d.truth.equals(d.repeat_purchase_90d.astype(int))
d['FN']=~d[m].any(axis=1)&d.truth.eq(1)
d['FP']=d[m].all(axis=1)&d.truth.eq(0)
d['discord']=d[m].nunique(axis=1)>1
d['all15']=(d.FN&~d[ens].any(axis=1))|(d.FP&d[ens].all(axis=1))
d['freq']=pd.cut(d.purchase_count_365d,[-1,2,5,np.inf],labels=['0 a 2','3 a 5','6 ou mais'])
assert d.freq.notna().all()
d['period']=pd.Categorical(d.period,categories=['P3','P4','P5','Holdout'],ordered=True)
h=d[d.period=='Holdout'].set_index('ID')
sv={n:pd.read_csv(out/f'shap_{n}.csv',index_col='ID').loc[h.index] for n in m}
for n in m:
    assert np.array_equal(sv[n].sum(axis=1)>=0,h[n])
imp=pd.read_csv(out/'importancia.csv',index_col=0)
assert imp.idxmax().eq('purchase_count_365d').all()
counts=d.groupby(['period','freq'],observed=True).agg(n=('ID','size'),yes=('truth','sum'),fp=('FP','sum'),fn=('FN','sum'),discord=('discord','sum'),all15=('all15','sum'))
counts.to_csv(out/'frequencia.csv')
print(counts)
print(h.groupby('freq',observed=True).all15.sum())
print('Ensembles',h[ens].all(axis=1)[h.truth==0].sum(),(~h[ens].any(axis=1))[h.truth==1].sum())
assert len(h)==970 and h.all15.sum()==168 and h.FP.sum()==107 and h.FN.sum()==65
assert x.prior_purchase_count.eq(0).sum()==603 and x.days_since_previous_purchase.lt(0).sum()==16
assert (x.days_since_previous_purchase.isna()&x.prior_purchase_count.gt(0)).sum()==193
d['gap']=np.select([d.prior_purchase_count.eq(0),d.days_since_previous_purchase.isna()|d.days_since_previous_purchase.lt(0)],['Primeira compra','Histórico com intervalo ausente ou inválido'],'Intervalo conhecido')
d['cohort']=np.where(d.customer_since_year.eq(2015),'2015','Outros anos')
d['recent']=np.where(d.purchase_count_90d.gt(0),'Com compras','Sem compras')
def groups(f: pd.DataFrame,field: str) -> pd.DataFrame:
    """Summarise observed labels and shared errors per group."""
    return f.groupby(['period',field],observed=True).agg(n=('ID','size'),yes=('truth','sum'),fp=('FP','sum'),fn=('FN','sum'),discord=('discord','sum'))
segments=pd.concat([groups(d,'gap'),groups(d,'cohort'),groups(d[d.freq=='3 a 5'],'recent')],keys=['intervalo','coorte','90d em 3 a 5'],names=['tipo','period','grupo'])
segments.to_csv(out/'segmentos.csv')
print(segments.xs('Holdout',level='period'))
valid=d[d.purchase_count_365d.between(1,5)&d.prior_mean_gap_days.gt(0)&d.days_since_previous_purchase.gt(0)].copy()
valid['curto']=valid.days_since_previous_purchase<valid.prior_mean_gap_days
gap=valid.groupby(['period','freq','curto'],observed=True).truth.agg(['size','sum','mean'])
gap.to_csv(out/'ritmo.csv')
