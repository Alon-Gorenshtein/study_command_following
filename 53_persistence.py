"""Persistence/reliability of command-following after it first appears, for Figure 3.
Among examinations performed AFTER a patient's first command-following, the fraction still showing
command-following, by time since first recovery, with patient-cluster bootstrap 95% CIs.
Also the mutually-exclusive fate partition (stable / relapsed-recovered / relapsed-not-following).
Outputs intermediate/persistence.json."""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, config as C

traj=pd.read_parquet(C.INT/"traj.parquet"); mlr=pd.read_parquet(C.INT/"motor_long_rev.parquet")
rc=traj[(traj.base_follow==0)&(traj.ever_obey==1)].copy()
m=mlr.merge(rc[["stay_id","first_obey_hr"]],on="stay_id",how="inner")
m["since"]=m["hr"]-m["first_obey_hr"]
post=m[m["since"]>0][["stay_id","since","obeys"]].copy()
edges=[0,6,12,24,48,72,120,168]; cen=[(edges[i]+edges[i+1])/2/24 for i in range(len(edges)-1)]
post["b"]=pd.cut(post["since"],bins=edges,labels=False)
# per-patient per-bin follow/total counts (for fast cluster bootstrap)
agg=post.groupby(["stay_id","b"])["obeys"].agg(["sum","count"]).reset_index()
nb=len(edges)-1
piv_f=agg.pivot_table(index="stay_id",columns="b",values="sum",fill_value=0).reindex(columns=range(nb),fill_value=0).values
piv_n=agg.pivot_table(index="stay_id",columns="b",values="count",fill_value=0).reindex(columns=range(nb),fill_value=0).values
pt=(piv_f.sum(0)/piv_n.sum(0))*100
rng=np.random.default_rng(0); N=piv_f.shape[0]; B=600; bs=[]
for _ in range(B):
    idx=rng.integers(0,N,N)
    bs.append(piv_f[idx].sum(0)/np.maximum(piv_n[idx].sum(0),1)*100)
bs=np.vstack(bs); lo=np.percentile(bs,2.5,0); hi=np.percentile(bs,97.5,0)

cr=rc["crossings"].values; endf=(cr%2==1)
fate={"stable":round(100*float((cr==1).mean()),1),
      "relapsed_recovered":round(100*float(((cr>=2)&endf).mean()),1),
      "relapsed_not":round(100*float(((cr>=2)&(~endf)).mean()),1)}
out={"centers_days":[round(c,3) for c in cen],
     "pct":[round(float(v),1) for v in pt],"lo":[round(float(v),1) for v in lo],"hi":[round(float(v),1) for v in hi],
     "next_exam_confirm":round(100-100*float(rc.transient_first.mean()),1),
     "overall_notfollowing_post":round(100*float(1-post["obeys"].mean()),1),
     "n_recoverers":int(len(rc)),"fate":fate}
json.dump(out,open(C.INT/"persistence.json","w"),indent=2)
print(json.dumps(out,indent=2))
