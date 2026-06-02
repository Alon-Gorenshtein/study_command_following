"""Reconcile to a single 3-state competing-risks model (recovery / death-or-hospice /
alive-discharge-without-recovery) for ALL descriptive CIF reporting, and complete the sedation
contrast table (exposed%, reference%, RR[95% CI] for every contrast, with explicit reference groups).
Outputs intermediate/threestate_digest.json and intermediate/sed_table.json.
"""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, config as C
from lib_cif import aalen_johansen, cif_bootstrap, cif_perm_test

traj=pd.read_parquet(C.INT/"traj.parquet")     # full-set (figures use this); 3-state recomputed here
ml=pd.read_parquet(C.INT/"motor_long_rev.parquet")
nf=traj[traj.base_follow==0].copy()
PH=["AIS","TBI","ICH","SAH","SDH","anoxic"]

def build3(s):
    t=np.clip(np.where(s.ever_obey==1,s.first_obey_hr,s.los_icu_h).astype(float),0.1,336)
    e=np.where(s.ever_obey==1,1,np.where(s.death_or_hospice==1,2,3)).astype(int); return t,e
grid=np.array([24,72,168,336]); H=["24","72","168","336"]

t,e=build3(nf); r=aalen_johansen(t,e,[1,2,3],grid)
lo,hi=cif_bootstrap(t,e,[1,2,3],grid,1,B=400)
out={"overall":{"n":int(len(nf)),
  "recovery":dict(zip(H,[round(float(v),3) for v in r[1]])),
  "recovery_lo":dict(zip(H,[round(float(v),3) for v in lo])),
  "recovery_hi":dict(zip(H,[round(float(v),3) for v in hi])),
  "death_hospice":dict(zip(H,[round(float(v),3) for v in r[2]])),
  "alive_discharge":dict(zip(H,[round(float(v),3) for v in r[3]])),
  "sum_336":round(float(r[1][-1]+r[2][-1]+r[3][-1]),3),
  "median_first_obey_h":round(float(nf.loc[nf.ever_obey==1,"first_obey_hr"].median()),1)}}
# per phenotype recovery CIF (3-state)
rows=[]
for p in PH:
    s=nf[nf.phenotype==p]; ts,es=build3(s); rr=aalen_johansen(ts,es,[1,2,3],grid)
    out[p]={"n":int(len(s)),"recovery":dict(zip(H,[round(float(v),3) for v in rr[1]])),
            "death_hospice":dict(zip(H,[round(float(v),3) for v in rr[2]])),
            "alive_discharge":dict(zip(H,[round(float(v),3) for v in rr[3]]))}
    rows.append(dict(phenotype=p,**{f"rec_{h}":round(float(v),3) for h,v in zip(H,rr[1])}))
# 72h phenotype contrasts vs AIS (3-state recovery), permutation
out["perm_72h_vs_AIS"]={}
for p in PH:
    if p=="AIS": continue
    s=nf[nf.phenotype.isin(["AIS",p])]; ts,es=build3(s)
    d,pv=cif_perm_test(ts,es,(s.phenotype==p).values,[1,2,3],1,72.0,B=1000)
    out["perm_72h_vs_AIS"][p]={"diff":round(float(d),3),"p":round(float(pv),4)}
# RMST (area under 3-state recovery CIF) by phenotype, days
fine=np.linspace(6,336,40)
def rmst(s,B=300):
    ts,es=build3(s); cif=aalen_johansen(ts,es,[1,2,3],fine); val=float(np.trapz(cif[1],fine))/24
    rng=np.random.default_rng(1); bs=[]
    for _ in range(B):
        bi=rng.integers(0,len(s),len(s)); ss=s.iloc[bi]; tt,ee=build3(ss)
        bs.append(np.trapz(aalen_johansen(tt,ee,[1,2,3],fine)[1],fine)/24)
    return round(val,1),round(float(np.percentile(bs,2.5)),1),round(float(np.percentile(bs,97.5)),1)
out["rmst_days"]={p:dict(zip(["est","lo","hi"],rmst(nf[nf.phenotype==p]))) for p in PH}
json.dump(out,open(C.INT/"threestate_digest.json","w"),indent=2)
pd.DataFrame(rows).to_csv(C.TAB/"table_cif3.csv",index=False)

# ---------- complete sedation contrast table ----------
def rr_cluster(df,flagcol,B=2000):
    g=df.groupby("stay_id")
    cnt=pd.DataFrame({"a_nf":g.apply(lambda d:int((d[flagcol]&(d.score<C.OBEYS)).sum())),
                      "a_n":g.apply(lambda d:int(d[flagcol].sum())),
                      "b_nf":g.apply(lambda d:int(((~d[flagcol])&(d.score<C.OBEYS)).sum())),
                      "b_n":g.apply(lambda d:int((~d[flagcol]).sum()))}).values.astype(float)
    def stat(c):
        a_nf,a_n,b_nf,b_n=c.sum(0); return (a_nf/a_n),(b_nf/b_n),(a_nf/a_n)/(b_nf/b_n)
    ea,eb,rr=stat(cnt); rng=np.random.default_rng(0)
    rrs=[stat(cnt[rng.integers(0,len(cnt),len(cnt))])[2] for _ in range(B)]
    return dict(exposed_pct=round(100*ea,1),ref_pct=round(100*eb,1),RR=round(rr,3),
                lo=round(float(np.percentile(rrs,2.5)),3),hi=round(float(np.percentile(rrs,97.5)),3),
                n_exposed=int(cnt[:,1].sum()),n_ref=int(cnt[:,3].sum()))
sed={}
sed["deep_vs_light"]={**rr_cluster(ml[ml.rass.notna()].assign(deep=ml.loc[ml.rass.notna(),"rass"]<=-4),"deep"),
                      "reference":"examinations with RASS > -4"}
sed["hypnotic_vs_none"]={**rr_cluster(ml.assign(hypnotic=ml.hypnotic.astype(bool)),"hypnotic"),
                         "reference":"no active hypnotic infusion"}
sed["opioid_vs_none"]={**rr_cluster(ml.assign(opioid=ml.opioid.astype(bool)),"opioid"),
                       "reference":"no active opioid infusion"}
sed["vent_vs_none"]={**rr_cluster(ml.assign(vent_active=ml.vent_active.astype(bool)),"vent_active"),
                     "reference":"no active invasive ventilation"}
off=ml[(~ml.hypnotic)&(ml.hrs_since_hyp_stop.notna())].copy(); off["recent"]=off.hrs_since_hyp_stop<=6
sed["recent_stop_vs_longoff"]={**rr_cluster(off,"recent"),
                               "reference":"examinations >6 h after stopping a hypnotic (off hypnotic only)"}
# RASS-level dose-response (non-following share by integer RASS)
dr=ml[ml.rass.notna()].groupby(ml.rass.round())["score"].apply(lambda x:float((x<C.OBEYS).mean()))
sed["rass_doseresponse"]={str(int(k)):round(float(v),3) for k,v in dr.items()}
json.dump(sed,open(C.INT/"sed_table.json","w"),indent=2)
print("3-state overall:",out["overall"]["recovery"],"sum336=",out["overall"]["sum_336"])
print("3-state phenotype rec_336:",{p:out[p]["recovery"]["336"] for p in PH})
print("sed contrasts:",json.dumps({k:{kk:sed[k][kk] for kk in ('exposed_pct','ref_pct','RR','lo','hi')} for k in sed if k!='rass_doseresponse'},indent=1))
