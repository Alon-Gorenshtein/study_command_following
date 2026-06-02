import sys; sys.path.insert(0,"code")
import pandas as pd, numpy as np, config as C

co = pd.read_parquet(C.INT/"cohort.parquet")
bi = co[(co.phenotype!="comparator") & (co.first_stay)].copy()
ch = pd.read_parquet(C.INT/"chart.parquet")
inf = pd.read_parquet(C.INT/"infusions.parquet")

m = ch[ch.itemid==223901].copy()
m["score"] = m["value"].map(C.MOTOR_SCORE)
m = m.dropna(subset=["score"]).merge(
        bi[["stay_id","phenotype","intime","outtime","hospital_expire_flag",
            "discharge_location","deathtime","age","gender"]], on="stay_id", how="inner")
m["hr"] = (m["charttime"]-m["intime"]).dt.total_seconds()/3600
m = m[(m.hr>=-2)&(m.hr<=24*60)].sort_values(["stay_id","charttime"])

# interval tags (sedative, nmb) per exam via per-stay interval membership
def make_tagger(cls):
    by={sid:g[["starttime","endtime"]].values for sid,g in inf[inf.cls==cls].groupby("stay_id")}
    def tag(sid,t):
        iv=by.get(sid)
        return bool(iv is not None and np.any((iv[:,0]<=t)&(t<=iv[:,1])))
    return tag
sed_tag, nmb_tag = make_tagger("sedative"), make_tagger("nmb")
m["sed"] = [sed_tag(s,t) for s,t in zip(m.stay_id.values, m.charttime.values)]
m["nmb"] = [nmb_tag(s,t) for s,t in zip(m.stay_id.values, m.charttime.values)]
m["obeys"] = (m["score"]>=C.OBEYS).astype(int)
m.to_parquet(C.INT/"motor_long.parquet", index=False)

rows=[]
for sid,g in m.groupby("stay_id"):
    g=g.sort_values("hr"); s=g["score"].values; hr=g["hr"].values; ob=g["obeys"].values
    n=len(g)
    if n < C.MIN_MOTOR_EXAMS: continue
    base=g[g.hr<=C.BASELINE_WINDOW_H]
    base_follow = int(base["score"].iloc[0]>=C.OBEYS) if len(base) else int(s[0]>=C.OBEYS)
    idx=np.where(ob==1)[0]
    ever=len(idx)>0
    first_obey_hr = float(hr[idx[0]]) if ever else np.nan
    transient = int(idx[0]+1<n and s[idx[0]+1]<C.OBEYS) if ever else np.nan
    crossings = int(np.sum(np.abs(np.diff(ob)))) if n>1 else 0
    # sustained = ends following commands AND no crossing in final 24h window (>=2 exams)
    last=hr[-1]; win=g[g.hr>=last-C.STABLE_EMERGENCE_H]
    sustained = int(ever and ob[-1]==1 and (win["obeys"]==1).all() and len(win)>=2)
    r=g.iloc[0]
    death = (int(r.hospital_expire_flag)==1) or (str(r.discharge_location).upper()=="HOSPICE")
    rows.append(dict(stay_id=int(sid), phenotype=r.phenotype, n_motor=n, age=float(r.age),
        gender=r.gender, base_follow=base_follow, ever_obey=int(ever), first_obey_hr=first_obey_hr,
        transient_first=transient, crossings=crossings, sustained=sustained,
        frac_obey_post=float(ob[idx[0]:].mean()) if ever else np.nan,
        sed_frac=float(g["sed"].mean()), any_nmb=int(g["nmb"].any()),
        hospital_expire_flag=int(r.hospital_expire_flag), discharge_location=r.discharge_location,
        death_or_hospice=int(death),
        los_icu_h=float((r.outtime-r.intime).total_seconds()/3600)))
traj=pd.DataFrame(rows)
traj.to_parquet(C.INT/"traj.parquet",index=False)
nf=traj[traj.base_follow==0]
print("eligible stays:",len(traj)," initial non-followers:",len(nf),
      " ever-obey among them: %d (%.1f%%)"%((nf.ever_obey==1).sum(),100*(nf.ever_obey==1).mean()))
print(" transient first obey: %.1f%%"%(100*traj.loc[(traj.base_follow==0)&(traj.ever_obey==1),"transient_first"].mean()))
