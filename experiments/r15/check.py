"""Verify the decisions independently and inspect the repeated false negatives from R14."""
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
raw=pd.read_csv(out.parents[1]/'data/train.csv',parse_dates=['purchase_date']).dropna(subset=['purchase_date'])
raw=raw.sort_values('purchase_date',kind='stable')
summary=pd.read_csv(out/'resultados.csv')
allrows=pd.read_csv(out/'decisoes.csv')
assert len(summary)==32 and allrows.ID.is_unique
for period,records in summary.groupby('period'):
    df=pd.read_csv(out/f'{period}.csv',float_precision='round_trip')
    inner=df[df.fold!=6]
    test=df[df.fold==6]
    evaluated=allrows[allrows.period==period]
    assert np.array_equal(evaluated.ID,test.ID)
    for row in records.itertuples():
        grid=np.arange(5,96)/100
        positive=inner[row.model].values[:,None]>=grid
        f=2*(positive*inner.truth.values[:,None]).sum(0)/(positive.sum(0)+inner.truth.sum())
        assert grid[f.argmax()]==row.threshold and abs(f.max()-row.inner_f1)<1e-10
        p=test[row.model].values>=row.threshold
        assert np.array_equal(p,evaluated[row.model])
        tp=(p*evaluated.truth).sum()
        assert abs(2*tp/(p.sum()+evaluated.truth.sum())-row.f1)<1e-10
        assert row.fp==p.sum()-tp and row.fn==evaluated.truth.sum()-tp
        assert row.fp_fixed+row.fn_fixed+row.fp_new+row.fn_new==(p!=evaluated.V45).sum()
test=pd.read_csv(out/'Holdout.csv').query('fold==6')
z=raw[raw.ID.isin(test.ID)]
past=raw[raw.purchase_date<z.purchase_date.min()-pd.Timedelta(days=90)]
assert len(past)==5311
history=past[past.customer_id==652651]
assert len(history)==8 and history.repeat_purchase_90d.sum()==0
case=z.loc[z.customer_id.eq(652651),['purchase_date','ID','repeat_purchase_90d']].copy()
case['uniform']=2.5/13
case['decay']=[2.5/(5+np.exp2(-((date-history.purchase_date).dt.days-90)/365).sum()) for date in case.purchase_date]
case=case.merge(test[['ID','V45','Historico','Recente']],on='ID')
for k in ['V45','Historico','Recente']:
    case[k+'_decision']=case[k]>=summary[(summary.period=='Holdout')&(summary.model==k)].threshold.item()
case.to_csv(out/'exemplo.csv',index=False)
print(case.to_string(index=False,float_format='{:.4f}'.format))
print('Checked 32 scores, thresholds and changes on',len(allrows),'outer purchases.')
