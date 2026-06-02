import sys; sys.path.insert(0,"code")
import pandas as pd, numpy as np, json, config as C
from lib_cif import aalen_johansen, cif_bootstrap

ml=pd.read_parquet(C.INT/"motor_long.parquet")
t=pd.read_parquet(C.INT/"traj.parquet")
elig=set(t.stay_id)             # restrict to eligible (>=3 motor exams) stays
ml=ml[ml.stay_id.isin(elig)].copy()
ml["nonfollow"]=(ml["score"]<C.OBEYS).astype(int)

out={}
# share of non-following exams that are sedation-coincident, overall + by phenotype
nfx=ml[ml.nonfollow==1]
out["nonfollow_exam_sed_share"]=round(float(nfx["sed"].mean()),3)
out["by_phenotype"]={ph:round(float(g["sed"].mean()),3) for ph,g in nfx.groupby("phenotype")}

# RR + risk difference of non-following for sed vs non-sed exams, stay-cluster bootstrap (vectorized:
# precompute per-stay 2x2 counts, resample stays with numpy, sum sampled counts).
g=ml.groupby("stay_id")
cnt=pd.DataFrame({
    "sed_nf":  g.apply(lambda d:int(((d.sed)&(d.nonfollow==1)).sum()), include_groups=False),
    "sed_n":   g.apply(lambda d:int((d.sed).sum()), include_groups=False),
    "nos_nf":  g.apply(lambda d:int(((~d.sed)&(d.nonfollow==1)).sum()), include_groups=False),
    "nos_n":   g.apply(lambda d:int((~d.sed).sum()), include_groups=False),
}).values.astype(float)   # rows=stays, cols=[sed_nf,sed_n,nos_nf,nos_n]
def rr_rd_from(c):
    sed_nf,sed_n,nos_nf,nos_n=c.sum(0)
    pa=sed_nf/sed_n; pb=nos_nf/nos_n
    return pa/pb, pa-pb
rr,rd=rr_rd_from(cnt)
rng=np.random.default_rng(0); ns=len(cnt); rrs=[]; rds=[]
for _ in range(2000):
    idx=rng.integers(0,ns,ns); r2,d2=rr_rd_from(cnt[idx]); rrs.append(r2); rds.append(d2)
out["RR_nonfollow_sed_vs_not"]={"RR":round(float(rr),3),
    "lo":round(float(np.percentile(rrs,2.5)),3),"hi":round(float(np.percentile(rrs,97.5)),3)}
out["RD_nonfollow_sed_vs_not"]={"RD":round(float(rd),3),
    "lo":round(float(np.percentile(rds,2.5)),3),"hi":round(float(np.percentile(rds,97.5)),3)}

# sensitivity: command-following CIF in never-sedated subset vs full (initial non-followers)
nf=t[t.base_follow==0].copy()
def build(s):
    time=np.clip(np.where(s.ever_obey==1,s.first_obey_hr,s.los_icu_h).astype(float),0.1,None)
    event=np.where(s.ever_obey==1,1,np.where(s.death_or_hospice==1,2,0)).astype(int)
    return time,event
grid=np.array([72.0])
ti,ev=build(nf); full=aalen_johansen(ti,ev,[1,2],grid)[1][0]
ns=nf[nf.sed_frac==0]
tin,evn=build(ns); never=aalen_johansen(tin,evn,[1,2],grid)[1][0]
out["never_sedated"]={"n":int(len(ns)),"cif_obey_72h":round(float(never),4),
                      "full_cif_obey_72h":round(float(full),4)}
json.dump(out,open(C.INT/"aim3.json","w"),indent=2)
pd.DataFrame([{"phenotype":k,"nonfollow_sed_share":v} for k,v in out["by_phenotype"].items()]
    ).to_csv(C.TAB/"table_sedation.csv",index=False)
print(json.dumps(out,indent=2))
