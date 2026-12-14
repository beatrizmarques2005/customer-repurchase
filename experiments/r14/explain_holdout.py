"""Reproduce the R13 holdout and decompose each component's decision margin."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

from settings import ROOT, OUT, REPORTS, TASK, make_pipeline, clean_training_rows, purchases, task_data, json, np, pd
from src.explain import transformed, shap
from scipy.special import logit

probs=pd.read_csv(HERE/'inputs/probabilidades.csv',float_precision='round_trip').query("period=='Holdout' and fold==6")
scores=pd.read_csv(HERE/'inputs/resultados.csv').query("period=='Holdout' and method=='solo'").set_index('model')
rows=[]
for name,run in REPORTS.items():
    report=json.loads((HERE/f'inputs/{name}.json').read_text(encoding='utf8'))
    c=report['config']
    frame=clean_training_rows(purchases(c,ROOT,'train'),c)
    x,y,d,dev,h=task_data(frame,c,TASK)
    assert np.array_equal(frame.loc[y.index[h],'ID'],probs.ID)
    assert pd.to_datetime(d[dev]).max()+pd.Timedelta(days=90)<pd.to_datetime(d[h]).min()
    pipe=make_pipeline(c,TASK)
    pipe[-1].set_params(**report['model_params'])
    pipe.fit(x.iloc[dev],y.iloc[dev])
    data=transformed(pipe,x.iloc[h])
    p=pipe[-1].predict_proba(data.to_numpy())[:,1]
    np.testing.assert_allclose(p,probs[name],atol=1e-10,rtol=0)
    values=shap.TreeExplainer(pipe[-1],feature_perturbation='tree_path_dependent')(data)
    np.testing.assert_allclose(values.base_values+values.values.sum(axis=1),logit(p),atol=1e-7)
    cats=c['features']['categorical']
    fields=[next((key for key in cats if col.startswith(key+'_') and not col.endswith('_was_missing')),col) for col in data]
    vals=pd.DataFrame(values.values,index=probs.ID,columns=fields).T.groupby(level=0).sum().T
    t=scores.loc[name,'threshold']
    vals['baseline']=values.base_values-logit(t)
    np.testing.assert_allclose(vals.sum(axis=1),logit(p)-logit(t),atol=1e-7)
    vals.to_csv(HERE/f'shap_{name}.csv')
    if 'customer_repeat_rate' in data:
        pd.DataFrame({'ID':probs.ID,'rate':data['customer_repeat_rate'].to_numpy()}).to_csv(HERE/f'rate_{name}.csv',index=False)
    imp=vals.drop(columns='baseline').abs().mean().sort_values(ascending=False)
    rows.append(imp.rename(name))
    print(name,vals.baseline.mean(),imp.head(8).round(3).to_dict(),flush=True)
pd.concat(rows,axis=1).fillna(0).to_csv(HERE/'importancia.csv')
