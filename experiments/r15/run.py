"""One change at a time against V45 on the R13 temporal windows."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

from settings import ROOT, OUT, TASK, REPORTS, np, pd, json, purchases, clean_training_rows, task_data, make_pipeline, clone, splitter
from src.history import CustomerRepeatRate
from src.models import VoteSelector
from src.explain import shap
from concurrent.futures import ProcessPoolExecutor
from src.features import make_features

PERIODS=['P3','P4','P5','Holdout']
HALF_LIFE=365
OPTIONS=dict(prior=.5,smoothing=5,horizon_days=90,last_n=None)

def rates(keys: pd.DataFrame, y: pd.Series, i: np.ndarray, j: np.ndarray) -> tuple:
    """Compare project history with exponential decay since each outcome became observable."""
    lookup=CustomerRepeatRate('customer_id','purchase_date',OPTIONS).fit(keys.iloc[i],y.iloc[i])
    query=keys.iloc[np.r_[i,j]].reset_index(drop=True)
    uniform=lookup.transform(query).customer_repeat_rate.to_numpy()
    decay=np.full(len(query),OPTIONS['prior'])
    prior=OPTIONS['prior']*OPTIONS['smoothing']
    for k,idx in query.groupby('customer_id').indices.items():
        if k not in lookup.history_:
            continue
        past,counts=lookup.history_[k]
        cutoff=query.purchase_date.to_numpy(dtype='datetime64[D]')[idx]-np.timedelta64(90,'D')
        age=(cutoff[:,None]-past).astype(int)
        known=age>0
        w=known*np.exp2(-age/HALF_LIFE)
        labels=np.diff(counts)
        decay[idx]=(w@labels+prior)/(w.sum(axis=1)+OPTIONS['smoothing'])
        np.testing.assert_allclose(uniform[idx],(known@labels+prior)/(known.sum(axis=1)+OPTIONS['smoothing']))
    return uniform,decay

def run(period: str) -> str:
    """Refit the preparation, selectors and all classifiers inside each split."""
    report=json.loads((ROOT/f"results/reports/classifier_f1-{REPORTS['V45']}.json").read_text(encoding='utf8'))
    c=report['config']
    frame=clean_training_rows(purchases(c,ROOT,'train'),c)
    x,y,d,dev,h=task_data(frame,c,TASK)
    d=pd.to_datetime(d)
    keys=frame.loc[y.index,['customer_id','purchase_date']].copy()
    keys['purchase_date']=d
    pipe=make_pipeline(c,TASK)
    pipe[-1].set_params(**report['model_params'])
    options={k:v for k,v in c[TASK]['selection'].items() if k!='enabled'}
    if period=='Test':
        test=purchases(c,ROOT,'test')
        ref=test[['ID']].copy()
        assert test.ID.equals(ref.ID)
        keys=pd.concat([keys,test[['customer_id','purchase_date']]],ignore_index=True)
        x=pd.concat([x,make_features(test,c)],ignore_index=True)
        d=pd.to_datetime(keys.purchase_date)
        folds=[(np.arange(len(y)),np.arange(len(y),len(x)))]
    else:
        a,b=(splitter(c,TASK,d[dev])[2:]+[(np.flatnonzero(dev),np.flatnonzero(h))])[PERIODS.index(period)]
        folds=[(a[i],a[j]) for i,j in splitter(c,TASK,d.iloc[a])]+[(a,b)]
    predictions=[]
    selected=[]
    for fold,(i,j) in enumerate(folds,1):
        assert d.iloc[i].max()+pd.Timedelta(days=90)<d.iloc[j].min()
        if period=='Test':
            z=ref.copy()
        else:
            z=frame.loc[y.index[j],['ID','customer_id']].copy().assign(period=period,fold=fold,truth=y.iloc[j].to_numpy())
            assert np.array_equal(z.ID,frame.loc[y.index[j],'ID'])
        target=y.iloc[i].to_numpy()
        prep=clone(pipe[:-1])
        train=prep.fit_transform(x.iloc[i],target)
        val=prep.transform(x.iloc[j])
        cols=prep.named_steps['prep'].get_feature_names_out()
        base=clone(pipe[-1]).fit(train,target)
        z['V45']=base.predict_proba(val)[:,1]
        rows=x.iloc[np.r_[i,j]]
        count=rows.purchase_count_365d.to_numpy()
        counts=np.column_stack([rows.purchase_count_90d,rows.purchase_count_180d-rows.purchase_count_90d,
                                count-rows.purchase_count_180d])
        assert (counts>=0).all()
        intensity=counts*90/np.array([90,90,185])
        trend=(intensity[:,0]+intensity[:,1])/2-intensity[:,2]
        variation=intensity.std(axis=1)/np.maximum(intensity.mean(axis=1),1e-10)
        uniform,decay=rates(keys,y,i,j)
        insert=np.flatnonzero(np.char.startswith(np.asarray(cols,dtype=str),'categorical__'))[0]
        for name,f in [('Historico',uniform),('Recente',decay),('Tendencia',trend),('Variacao',variation)]:
            tr=np.insert(train,insert,f[:len(i)],axis=1)
            va=np.insert(val,insert,f[len(i):],axis=1)
            z[name]=clone(base).fit(tr,target).predict_proba(va)[:,1]
        # Keep the global class weights so splitting by frequency does not rebalance the classes locally.
        groups=np.digitize(count,[3,6])
        specialist=np.full(len(j),np.nan)
        for group in range(3):
            use=groups[:len(i)]==group
            predict=groups[len(i):]==group
            if not predict.any():
                continue
            if use.sum()<2*base.min_samples_leaf or len(np.unique(target[use]))<2:
                specialist[predict]=z.V45.to_numpy()[predict]
                continue
            weights=len(i)/(2*np.bincount(target.astype(int)))
            expert=clone(base).set_params(class_weight=None)
            expert.fit(train[use],target[use],sample_weight=weights[target[use].astype(int)])
            specialist[predict]=expert.predict_proba(val[predict])[:,1]
        z['Especialistas']=specialist
        vote=VoteSelector(TASK,**options,random_state=c['seed']).fit(train,target).get_support()
        assert vote.sum()>0
        # The SHAP ranking only sees the training rows, including in the inner folds.
        importance=np.abs(shap.TreeExplainer(base)(train).values).mean(axis=0)
        ranked=np.argsort(-importance,kind='stable')[:vote.sum()]
        for name,keep in [('Votos',np.flatnonzero(vote)),('SHAP',np.sort(ranked))]:
            z[name]=clone(base).fit(train[:,keep],target).predict_proba(val[:,keep])[:,1]
            selected.append(dict(period=period,fold=fold,method=name,k=len(keep),features='|'.join(cols[keep])))
        assert z.notna().all().all()
        predictions.append(z)
        print(period,fold,len(i),vote.sum(),flush=True)
    pd.concat(predictions).to_csv(HERE/f'{period}.csv',index=False)
    pd.DataFrame(selected).to_csv(HERE/f'{period}_selection.csv',index=False)
    return period

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(run,PERIODS)))
    run('Test')
