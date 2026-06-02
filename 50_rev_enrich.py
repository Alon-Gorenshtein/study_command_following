"""Revision enrichment: build a per-examination table with drug-class-resolved sedation, nearest RASS,
time since sedation discontinuation, and ventilation status; and an NMB-EXCLUDED per-stay trajectory
(the new primary analysis). Outputs motor_long_rev.parquet, traj_rev.parquet, intermediate/nmb_report.json
"""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, config as C

HYPNOTIC={"propofol","midazolam","dexmedetomidine","ketamine","lorazepam","pentobarbital"}
OPIOID={"fentanyl","fentanyl_push"}

co=pd.read_parquet(C.INT/"cohort.parquet")
bi=co[(co.phenotype!="comparator")&(co.first_stay)].copy()
ch=pd.read_parquet(C.INT/"chart.parquet")
inf=pd.read_parquet(C.INT/"infusions.parquet")
pe=pd.read_csv(C.ICU/"procedureevents.csv.gz",usecols=["stay_id","itemid","starttime","endtime"])
vent_iv=pe[pe.itemid==225792].copy()
vent_iv["starttime"]=pd.to_datetime(vent_iv["starttime"]); vent_iv["endtime"]=pd.to_datetime(vent_iv["endtime"])
vent_stays=set(vent_iv.stay_id)

# motor exams
m=ch[ch.itemid==223901].copy(); m["score"]=m["value"].map(C.MOTOR_SCORE); m=m.dropna(subset=["score"])
m=m.merge(bi[["stay_id","phenotype","intime","outtime","hospital_expire_flag","discharge_location",
              "age","gender"]],on="stay_id",how="inner")
m["charttime"]=pd.to_datetime(m["charttime"]); m["intime"]=pd.to_datetime(m["intime"])
m["hr"]=(m["charttime"]-m["intime"]).dt.total_seconds()/3600
m=m[(m.hr>=-2)&(m.hr<=24*60)].sort_values(["stay_id","charttime"])
m["obeys"]=(m["score"]>=C.OBEYS).astype(int)

# nearest RASS within 2h (merge_asof per stay)
rass=ch[ch.itemid==228096].copy()
rass["rass"]=rass["value"].astype(str).str.extract(r'(-?\d+)').astype(float)
rass=rass.dropna(subset=["rass"]).merge(bi[["stay_id","intime"]],on="stay_id",how="inner")
rass["charttime"]=pd.to_datetime(rass["charttime"])
rass=rass[["stay_id","charttime","rass"]].sort_values(["charttime"])
m=m.sort_values("charttime")
m=pd.merge_asof(m, rass, on="charttime", by="stay_id", direction="nearest", tolerance=pd.Timedelta("2h"))
m=m.sort_values(["stay_id","hr"])

# interval taggers by class
def intervals(label_set):
    sub=inf[inf.label.isin(label_set)]
    return {s:g[["starttime","endtime"]].values for s,g in sub.groupby("stay_id")}
HYP=intervals(HYPNOTIC); OPI=intervals(OPIOID); NMB={s:g[["starttime","endtime"]].values for s,g in inf[inf.cls=="nmb"].groupby("stay_id")}
VEN={s:g[["starttime","endtime"]].values for s,g in vent_iv.groupby("stay_id")}
def active(d,sid,t):
    iv=d.get(sid); return bool(iv is not None and np.any((iv[:,0]<=t)&(t<=iv[:,1])))
def last_stop_gap(d,sid,t):
    iv=d.get(sid)
    if iv is None: return np.nan
    ends=iv[:,1][iv[:,1]<=t]
    return (t-ends.max())/np.timedelta64(1,'h') if len(ends) else np.nan
tt=m["charttime"].values; sids=m["stay_id"].values
m["hypnotic"]=[active(HYP,s,t) for s,t in zip(sids,tt)]
m["opioid"]=[active(OPI,s,t) for s,t in zip(sids,tt)]
m["nmb"]=[active(NMB,s,t) for s,t in zip(sids,tt)]
m["vent_active"]=[active(VEN,s,t) for s,t in zip(sids,tt)]
m["sed"]=(m["hypnotic"]|m["opioid"])   # any continuous sedative/analgesic (back-compatible)
m["hrs_since_hyp_stop"]=[last_stop_gap(HYP,s,t) for s,t in zip(sids,tt)]
m["deep"]=(m["rass"]<=-4)              # deep sedation by RASS
m.to_parquet(C.INT/"motor_long_rev.parquet",index=False)

# NMB report
nmb_aff=m[m.nmb]
nmb_rep={"exams_total":int(len(m)),"exams_nmb":int(len(nmb_aff)),
         "pct_exams_nmb":round(100*len(nmb_aff)/len(m),2),
         "stays_any_nmb":int(nmb_aff.stay_id.nunique()),
         "by_phenotype_pct_exams":{p:round(100*float((g.nmb).mean()),2) for p,g in m.groupby("phenotype")}}
json.dump(nmb_rep,open(C.INT/"nmb_report.json","w"),indent=2)

# NMB-EXCLUDED primary trajectory
mx=m[~m.nmb].copy()
rows=[]
for sid,g in mx.groupby("stay_id"):
    g=g.sort_values("hr"); s=g["score"].values; hr=g["hr"].values; ob=g["obeys"].values; n=len(g)
    if n<C.MIN_MOTOR_EXAMS: continue
    base=g[g.hr<=C.BASELINE_WINDOW_H]
    base_follow=int(base["score"].iloc[0]>=C.OBEYS) if len(base) else int(s[0]>=C.OBEYS)
    has_base=int(len(base)>0)
    idx=np.where(ob==1)[0]; ever=len(idx)>0
    first_obey_hr=float(hr[idx[0]]) if ever else np.nan
    transient=int(idx[0]+1<n and s[idx[0]+1]<C.OBEYS) if ever else np.nan
    crossings=int(np.sum(np.abs(np.diff(ob)))) if n>1 else 0
    last=hr[-1]; win=g[g.hr>=last-C.STABLE_EMERGENCE_H]
    sustained=int(ever and ob[-1]==1 and (win["obeys"]==1).all() and len(win)>=2)
    r=g.iloc[0]
    death=(int(r.hospital_expire_flag)==1) or (str(r.discharge_location).upper()=="HOSPICE")
    rows.append(dict(stay_id=int(sid),phenotype=r.phenotype,n_motor=n,age=float(r.age),gender=r.gender,
        has_baseline_exam=has_base,base_follow=base_follow,ever_obey=int(ever),first_obey_hr=first_obey_hr,
        transient_first=transient,crossings=crossings,sustained=sustained,
        sed_frac=float(g["sed"].mean()),hyp_frac=float(g["hypnotic"].mean()),
        deep_frac=float(g["deep"].mean(skipna=True)) if g["deep"].notna().any() else np.nan,
        any_nmb_in_stay=int(m[(m.stay_id==sid)].nmb.any()),
        hospital_expire_flag=int(r.hospital_expire_flag),discharge_location=r.discharge_location,
        death_or_hospice=int(death),
        los_icu_h=float((pd.to_datetime(r.outtime)-pd.to_datetime(r.intime)).total_seconds()/3600)))
traj=pd.DataFrame(rows); traj.to_parquet(C.INT/"traj_rev.parquet",index=False)
nf=traj[traj.base_follow==0]
print("NMB report:",json.dumps(nmb_rep))
print("traj_rev: eligible=%d  non-followers=%d  ever-obey=%.3f  transient=%.3f"%(
  len(traj),len(nf),(nf.ever_obey==1).mean(),
  traj.loc[(traj.base_follow==0)&(traj.ever_obey==1),"transient_first"].mean()))
print("RASS available at %.1f%% of exams"%(100*m["rass"].notna().mean()))
