import sys; sys.path.insert(0,"code")
import pandas as pd, numpy as np, json, config as C
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

co=pd.read_parquet(C.INT/"cohort.parquet")[["stay_id","intime"]]
ml=pd.read_parquet(C.INT/"motor_long.parquet")   # already has intime + hr from 10_trajectory
t=pd.read_parquet(C.INT/"traj.parquet")
ch=pd.read_parquet(C.INT/"chart.parquet")

# mean RASS in first 24h per stay
rass=ch[ch.itemid==228096].merge(co,on="stay_id",how="inner").copy()
rass["hr"]=(pd.to_datetime(rass["charttime"])-pd.to_datetime(rass["intime"])).dt.total_seconds()/3600
rass["rass"]=rass["value"].astype(str).str.extract(r'(-?\d+)').astype(float)
rass24=rass[(rass.hr>=-2)&(rass.hr<=24)].groupby("stay_id")["rass"].mean()

# first-24h motor features per stay
m24=ml[(ml.hr>=-2)&(ml.hr<=24)].sort_values(["stay_id","hr"])
def feats(g):
    s=g["score"].values; hr=g["hr"].values
    slope=np.polyfit(hr,s,1)[0] if len(g)>=2 and np.ptp(hr)>0 else 0.0
    return pd.Series(dict(first_motor=s[0],last_motor=s[-1],min_motor=s.min(),max_motor=s.max(),
        motor_slope=slope,n_exam24=len(g),any_obey24=int((g["obeys"]==1).any()),
        sed_frac24=float(g["sed"].mean()),any_nmb24=int(g["nmb"].any())))
F=m24.groupby("stay_id").apply(feats, include_groups=False).reset_index()

# cohort: initial non-followers surviving >=24h (los>=24), with >=1 motor exam in 24h
d=t[(t.base_follow==0)&(t.los_icu_h>=24)].merge(F,on="stay_id",how="inner")
d=d.merge(rass24.rename("mean_rass24"),on="stay_id",how="left")
d["mean_rass24"]=d["mean_rass24"].fillna(d["mean_rass24"].median())
d["age"]=d["age"].fillna(d["age"].median())     # baseline linear model cannot take NaN
y=d["sustained"].astype(int).values

phd=pd.get_dummies(d["phenotype"],prefix="ph").astype(float)
fcols=["first_motor","last_motor","min_motor","max_motor","motor_slope","n_exam24","any_obey24",
       "sed_frac24","any_nmb24","mean_rass24","age"]
X=pd.concat([d[fcols].astype(float).reset_index(drop=True),phd.reset_index(drop=True)],axis=1).values
Xbase=pd.concat([d[["age"]].astype(float).reset_index(drop=True),phd.reset_index(drop=True)],axis=1).values

skf=StratifiedKFold(5,shuffle=True,random_state=0)
oof=np.zeros(len(y)); oofb=np.zeros(len(y))
for tr,te in skf.split(X,y):
    gb=HistGradientBoostingClassifier(max_depth=3,learning_rate=0.06,max_iter=300,
        l2_regularization=1.0,random_state=0).fit(X[tr],y[tr])
    oof[te]=gb.predict_proba(X[te])[:,1]
    lb=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(Xbase[tr],y[tr])
    oofb[te]=lb.predict_proba(Xbase[te])[:,1]

def auc_ci(yv,p,B=1000,seed=0):
    rng=np.random.default_rng(seed); n=len(yv); a=[]
    for _ in range(B):
        idx=rng.integers(0,n,n)
        if len(np.unique(yv[idx]))<2: continue
        a.append(roc_auc_score(yv[idx],p[idx]))
    return roc_auc_score(yv,p),np.percentile(a,2.5),np.percentile(a,97.5)

auc,lo,hi=auc_ci(y,oof); aucb,lob,hib=auc_ci(y,oofb)
# paired bootstrap delta AUROC
rng=np.random.default_rng(1); n=len(y); deltas=[]
for _ in range(1000):
    idx=rng.integers(0,n,n)
    if len(np.unique(y[idx]))<2: continue
    deltas.append(roc_auc_score(y[idx],oof[idx])-roc_auc_score(y[idx],oofb[idx]))
dP=2*min((np.array(deltas)<=0).mean(),(np.array(deltas)>=0).mean())
out={"n":int(len(y)),"prevalence_sustained":round(float(y.mean()),3),
  "model_AUROC":{"auc":round(float(auc),3),"lo":round(float(lo),3),"hi":round(float(hi),3)},
  "baseline_AUROC":{"auc":round(float(aucb),3),"lo":round(float(lob),3),"hi":round(float(hib),3)},
  "brier_model":round(float(brier_score_loss(y,oof)),3),
  "brier_baseline":round(float(brier_score_loss(y,oofb)),3),
  "delta_auc":{"mean":round(float(np.mean(deltas)),3),
    "lo":round(float(np.percentile(deltas,2.5)),3),"hi":round(float(np.percentile(deltas,97.5)),3),
    "p":round(float(dP),4)}}
pd.DataFrame({"stay_id":d["stay_id"],"y":y,"p_model":oof,"p_base":oofb}).to_parquet(C.INT/"oof_preds.parquet",index=False)
json.dump(out,open(C.INT/"aim4.json","w"),indent=2)
pd.DataFrame([out["model_AUROC"]|{"which":"model"},out["baseline_AUROC"]|{"which":"baseline"}]).to_csv(C.TAB/"table_model.csv",index=False)
print(json.dumps(out,indent=2))
