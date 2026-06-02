"""Clinical robustness analyses requested at review (no new ML):
 1. Time to SUSTAINED command-following (terminal maintained run; and two-consecutive defn) vs first.
 2. Recovery CIF stratified by baseline GCS-motor category.
 3. Sedation-clean recovery: first-following CIF using only INTERPRETABLE examinations
    (no neuromuscular blockade, not deeply sedated [RASS <= -4], no active hypnotic infusion).
 4. Split the competing event into in-hospital death vs hospice/comfort-care discharge.
Outputs intermediate/robustness_digest.json (+ table_sustained.csv, table_basemotor.csv)."""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, config as C
from lib_cif import aalen_johansen, cif_bootstrap

co=pd.read_parquet(C.INT/"cohort.parquet")
mlr=pd.read_parquet(C.INT/"motor_long_rev.parquet")          # NMB excluded already, has hypnotic/deep/rass flags
traj=pd.read_parquet(C.INT/"traj_rev.parquet")
GRID=np.array([24,72,168,336.]); H=["24","72","168","336"]
out={}

# ---------- 1. Sustained command-following ----------
nf=traj[traj.base_follow==0].copy()
byml={s:g.sort_values("hr") for s,g in mlr.groupby("stay_id")}
def sustained_onset(sid):
    g=byml.get(sid)
    if g is None: return np.nan
    ob=g["obeys"].values; hr=g["hr"].values
    if ob.sum()==0 or ob[-1]==0: return np.nan          # ends not following -> never sustained
    # start of terminal run of following
    i=len(ob)-1
    while i>0 and ob[i-1]==1: i-=1
    return float(hr[i])
def twoconsec_onset(sid):
    g=byml.get(sid)
    if g is None: return np.nan
    ob=g["obeys"].values; hr=g["hr"].values
    for k in range(len(ob)-1):
        if ob[k]==1 and ob[k+1]==1: return float(hr[k])
    return np.nan
nf["sus_hr"]=[sustained_onset(s) for s in nf.stay_id]
nf["two_hr"]=[twoconsec_onset(s) for s in nf.stay_id]
def cif_event(tcol):
    t=np.where(nf[tcol].notna(), nf[tcol], nf.los_icu_h).astype(float); t=np.clip(t,0.1,336)
    e=np.where(nf[tcol].notna(),1, np.where(nf.death_or_hospice==1,2,3)).astype(int)
    return aalen_johansen(t,e,[1,2,3],GRID)[1]
first_cif=cif_event_first=None
tf=np.clip(np.where(nf.ever_obey==1,nf.first_obey_hr,nf.los_icu_h).astype(float),0.1,336)
ef=np.where(nf.ever_obey==1,1,np.where(nf.death_or_hospice==1,2,3)).astype(int)
first_cif=aalen_johansen(tf,ef,[1,2,3],GRID)[1]
sus_cif=cif_event("sus_hr"); two_cif=cif_event("two_hr")
out["sustained"]={"first_following":dict(zip(H,[round(float(v),3) for v in first_cif])),
   "sustained_terminal_run":dict(zip(H,[round(float(v),3) for v in sus_cif])),
   "two_consecutive":dict(zip(H,[round(float(v),3) for v in two_cif])),
   "gap_first_minus_sustained_336":round(float(first_cif[-1]-sus_cif[-1]),3),
   "median_sustained_h":round(float(nf["sus_hr"].median()),1)}

# ---------- 2. Baseline GCS-motor stratification ----------
first_exam=mlr.sort_values("hr").groupby("stay_id").first()["score"]
nf["base_motor"]=nf["stay_id"].map(first_exam)
MOT={5:"Localizes pain",4:"Flexion-withdrawal",3:"Abnormal flexion",2:"Abnormal extension",1:"No response"}
rows=[]; out["baseline_motor"]={}
for sc in [5,4,3,2,1]:
    s=nf[nf.base_motor==sc]
    if len(s)<40: continue
    t=np.clip(np.where(s.ever_obey==1,s.first_obey_hr,s.los_icu_h).astype(float),0.1,336)
    e=np.where(s.ever_obey==1,1,np.where(s.death_or_hospice==1,2,3)).astype(int)
    cf=aalen_johansen(t,e,[1,2,3],GRID)[1]
    out["baseline_motor"][MOT[sc]]={"n":int(len(s)),"cif":dict(zip(H,[round(float(v),3) for v in cf]))}
    rows.append(dict(base_motor=MOT[sc],n=len(s),**{f"cif_{h}":round(float(v),3) for h,v in zip(H,cf)}))
pd.DataFrame(rows).to_csv(C.TAB/"table_basemotor.csv",index=False)

# ---------- 3. Sedation-clean recovery (interpretable exams only) ----------
mlr["interp"]=(~mlr["nmb"]) & (~((mlr["rass"]<=-4).fillna(False))) & (~mlr["hypnotic"])
mi=mlr[mlr["interp"]].copy()
bi=co[(co.phenotype!="comparator")&(co.first_stay)][["stay_id","los_icu_h" if False else "outtime","intime","hospital_expire_flag","discharge_location"]]
# rebuild baseline-nonfollower + first-following from interpretable exams
rows=[]
for sid,g in mi.groupby("stay_id"):
    g=g.sort_values("hr");
    base=g[g.hr<=C.BASELINE_WINDOW_H]
    bf=int(base["score"].iloc[0]>=C.OBEYS) if len(base) else int(g["score"].iloc[0]>=C.OBEYS)
    idx=np.where(g["obeys"].values==1)[0]
    rows.append((int(sid),bf,float(g["hr"].values[idx[0]]) if len(idx) else np.nan, int(len(idx)>0), len(g)))
ic=pd.DataFrame(rows,columns=["stay_id","base_follow","first_obey_hr","ever_obey","n_interp"])
ic=ic[ic.n_interp>=C.MIN_MOTOR_EXAMS].merge(traj[["stay_id","death_or_hospice","los_icu_h"]],on="stay_id",how="inner")
icn=ic[ic.base_follow==0]
ti=np.clip(np.where(icn.ever_obey==1,icn.first_obey_hr,icn.los_icu_h).astype(float),0.1,336)
ei=np.where(icn.ever_obey==1,1,np.where(icn.death_or_hospice==1,2,3)).astype(int)
ic_cif=aalen_johansen(ti,ei,[1,2,3],GRID)[1]
out["interpretable_only"]={"n":int(len(icn)),"cif":dict(zip(H,[round(float(v),3) for v in ic_cif])),
   "note":"baseline non-followers and first command-following defined only from interpretable examinations (no NMB, RASS>-4, no active hypnotic)"}

# ---------- 4. Split death vs hospice ----------
nfa=traj[traj.base_follow==0].copy()
death=(nfa["hospital_expire_flag"]==1); hospice=(~death)&(nfa["discharge_location"].astype(str).str.upper()=="HOSPICE")
# 4-state CIF: 1 recovery, 2 in-hospital death, 3 hospice/comfort discharge, 4 alive discharge not following
t=np.clip(np.where(nfa.ever_obey==1,nfa.first_obey_hr,nfa.los_icu_h).astype(float),0.1,336)
e=np.where(nfa.ever_obey==1,1,np.where(death,2,np.where(hospice,3,4))).astype(int)
r4=aalen_johansen(t,e,[1,2,3,4],GRID)
out["death_hospice_split"]={"n_competing_total":int((nfa.death_or_hospice==1).sum()),
   "n_inhospital_death":int(death.sum()),"n_hospice_discharge":int(hospice.sum()),
   "cif_inhospital_death":dict(zip(H,[round(float(v),3) for v in r4[2]])),
   "cif_hospice_comfort":dict(zip(H,[round(float(v),3) for v in r4[3]]))}

json.dump(out,open(C.INT/"robustness_digest.json","w"),indent=2)
pd.DataFrame([{"horizon_h":h,"first":out["sustained"]["first_following"][h],
              "sustained":out["sustained"]["sustained_terminal_run"][h],
              "two_consecutive":out["sustained"]["two_consecutive"][h]} for h in H]).to_csv(C.TAB/"table_sustained.csv",index=False)
print(json.dumps(out,indent=2))
