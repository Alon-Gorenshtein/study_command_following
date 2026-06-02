import sys; sys.path.insert(0,"code")
import pandas as pd, numpy as np, json, config as C
from lib_cif import aalen_johansen, cif_bootstrap, cif_perm_test

t=pd.read_parquet(C.INT/"traj.parquet")
nf=t[t.base_follow==0].copy()
# event codes: 1=command-following, 2=death/hospice, 0=censored (alive discharge w/o obey)
def build(s):
    time=np.where(s.ever_obey==1, s.first_obey_hr, s.los_icu_h).astype(float)
    time=np.clip(time,0.1,None)
    event=np.where(s.ever_obey==1,1, np.where(s.death_or_hospice==1,2,0)).astype(int)
    return time,event
grid=np.array(C.HORIZONS_H,float)
out={}
time,event=build(nf)
r=aalen_johansen(time,event,[1,2],grid)
lo,hi=cif_bootstrap(time,event,[1,2],grid,1,B=400)
H=[str(int(g)) for g in grid]
out["overall"]={"n":int(len(nf)),
  "cif_obey":dict(zip(H,[round(float(v),4) for v in r[1]])),
  "cif_obey_lo":dict(zip(H,[round(float(v),4) for v in lo])),
  "cif_obey_hi":dict(zip(H,[round(float(v),4) for v in hi])),
  "cif_death":dict(zip(H,[round(float(v),4) for v in r[2]])),
  "median_first_obey_h":round(float(nf.loc[nf.ever_obey==1,"first_obey_hr"].median()),1)}
rows=[]
for ph in C.PHENOTYPE_PRIORITY:
    s=nf[nf.phenotype==ph]
    if len(s)<40: continue
    ti,ev=build(s); rr=aalen_johansen(ti,ev,[1,2],grid)
    out[ph]={"n":int(len(s)),"cif_obey":dict(zip(H,[round(float(v),4) for v in rr[1]])),
             "cif_death":dict(zip(H,[round(float(v),4) for v in rr[2]]))}
    for g,v in zip(grid,rr[1]): rows.append(dict(phenotype=ph,horizon_h=int(g),cif_obey=round(float(v),4)))
# Gray-style permutation test: each phenotype vs AIS reference at 72h
out["perm_72h_vs_AIS"]={}
for ph in C.PHENOTYPE_PRIORITY:
    if ph=="AIS": continue
    s=nf[nf.phenotype.isin(["AIS",ph])]
    ti,ev=build(s)
    d,p=cif_perm_test(ti,ev,(s.phenotype==ph).values,[1,2],1,72.0,B=1000)
    out["perm_72h_vs_AIS"][ph]={"diff":round(float(d),4),"p":round(float(p),4)}
pd.DataFrame(rows).to_csv(C.TAB/"table_cif.csv",index=False)
json.dump(out,open(C.INT/"aim1.json","w"),indent=2)
print("overall:",json.dumps(out["overall"],indent=2))
print("perm vs AIS @72h:",out["perm_72h_vs_AIS"])
