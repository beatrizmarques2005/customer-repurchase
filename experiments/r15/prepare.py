"""Build the six R15 CSVs with thresholds selected on development folds."""
from pathlib import Path
import hashlib
import pandas as pd

out=Path(__file__).resolve().parent
sample=pd.read_csv(out.parents[1]/'data/sample_submission.csv')
test=pd.read_csv(out/'Test.csv',float_precision='round_trip')
assert test.ID.equals(sample.ID) and test.ID.is_unique and len(test)==986
scores=pd.read_csv(out/'resultados.csv').query("period=='Holdout'").set_index('model')
models={'Recente':'history decay 365d k=5','Tendencia':'180 vs 185 days','Variacao':'frequency dispersion',
        'Especialistas':'frequency specialists','Votos':'VoteSelector 2 votes','SHAP':'SHAP selection'}
folder=out/'kaggle'
folder.mkdir(exist_ok=True)
rows=[]
for v,(name,desc) in enumerate(models.items(),98):
    threshold=scores.loc[name,'threshold']
    assert test[name].between(0,1).all()
    result=sample.assign(repeat_purchase_90d=(test[name]>=threshold).astype(int))
    file=folder/f'ATI_Group_10_Version{v}.csv'
    result.to_csv(file,index=False,lineterminator='\r\n')
    assert pd.read_csv(file).equals(result) and list(result)==['ID','repeat_purchase_90d']
    rows.append(dict(version=v,file=file.name,model=name,threshold=threshold,positives=int(result.repeat_purchase_90d.sum()),
                     message=f'R15 HGB V45 | {desc} | threshold {threshold} | 5 folds gap 90d | experimental',
                     sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
df=pd.DataFrame(rows).merge(pd.read_csv(out/'resumo.csv'),on='model',validate='one_to_one')
assert len(df)==6 and df.sha256.is_unique
df.to_csv(out/'manifest.csv',index=False)
print(df[['version','model','threshold','positives']].to_string(index=False))


runs=df.merge(pd.read_csv(out/'scores.csv'),on=['file','sha256'],validate='one_to_one')
assert len(runs)==6 and runs.ref.is_unique
runs.to_csv(out/'comparacao_kaggle.csv',index=False)
