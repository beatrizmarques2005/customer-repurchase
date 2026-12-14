"""Evaluate the R15 models at their own internally selected F1 thresholds."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
out=Path(__file__).resolve().parent
r=out/'inputs'
sys.path.insert(0,str(r))
from compare import choose, differences, MODELS


periods=['P3','P4','P5','Holdout']
names=['V45','Historico','Recente','Tendencia','Variacao','Especialistas','Votos','SHAP']
labels=['V45','Histórico suavizado','Histórico com decaimento','Tendência semestral','Variação da frequência','Especialistas','VoteSelector','Seleção SHAP']
descriptions=dict(zip(names,labels))
ref=pd.read_csv(r/'decisoes.csv')
rows=[]
decisions=[]
for period in periods:
    data=pd.read_csv(out/f'{period}.csv',float_precision='round_trip')
    inner=data[data.fold<6]
    block=data[data.fold==6]
    original=ref[ref.period==period]
    assert set(inner.fold)==set(range(1,6)) and data.ID.is_unique and np.array_equal(block.ID,original.ID)
    y=block.truth.to_numpy(dtype=int)
    common_fp=original[MODELS].all(axis=1).to_numpy()&(y==0)
    common_fn=~original[MODELS].any(axis=1).to_numpy()&(y==1)
    result=block[['period','ID','customer_id','truth']].copy()
    for name in names:
        cv,t=choose(inner,name)
        p=block[name].to_numpy()
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        pred=p>=t
        result[name]=pred
        if name=='V45':
            assert np.array_equal(pred,original.V45)
        rows.append(dict(period=period,model=name,threshold=t,inner_f1=cv,f1=f1_score(y,pred),
                         tp=sum(pred&(y==1)),fp=sum(pred&(y==0)),fn=sum(~pred&(y==1)),
                         shared_fp_fixed=sum(common_fp&~pred),shared_fn_fixed=sum(common_fn&pred),
                         **differences(y,result.V45.to_numpy(),pred)))
    decisions.append(result)
scores=pd.DataFrame(rows)
scores.to_csv(out/'resultados.csv',index=False)
pd.concat(decisions).to_csv(out/'decisoes.csv',index=False)
s=scores.pivot(index='model',columns='period',values='f1').loc[names,periods]
s['media']=s[periods[:3]].mean(axis=1)
s['pior']=s[periods[:3]].min(axis=1)
s['delta']=s.Holdout-s.Holdout['V45']
ids,idx=np.unique(result.customer_id,return_inverse=True)
assert len(ids)==228 and common_fp.sum()==107 and common_fn.sum()==65
weights=np.random.default_rng(42).multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000)
boot={}
for n in names:
    p=result[n].to_numpy().astype(int)
    totals=weights@np.column_stack([np.bincount(idx,weights=v) for v in (p*y,p+y)])
    boot[n]=2*totals[:,0]/totals[:,1]
    s.loc[n,['low','high']]=np.quantile(boot[n]-boot['V45'],[.025,.975])
s.to_csv(out/'resumo.csv')
hold=scores[scores.period=='Holdout'].set_index('model')
print(s.round(5).to_string())
print(hold.round(5).to_string())
assert abs(s.loc['Historico','Holdout']-.7972389991371872)<1e-10
sel=pd.concat([pd.read_csv(out/f'{p}_selection.csv') for p in periods])
assert sel.groupby(['period','fold']).k.nunique().eq(1).all()
sel.to_csv(out/'selecao.csv',index=False)
