"""Revision analyses addressing reviewer comments 2,4,5,6,7,9.
Emits intermediate/revision_digest.json. Uses NMB-excluded data as primary (traj_rev, motor_long_rev)."""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, warnings, config as C
warnings.filterwarnings("ignore")
import statsmodels.api as sm
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from lib_cif import aalen_johansen, cif_bootstrap

co=pd.read_parquet(C.INT/"cohort.parquet")
ml=pd.read_parquet(C.INT/"motor_long_rev.parquet")
traj=pd.read_parquet(C.INT/"traj_rev.parquet")
inf=pd.read_parquet(C.INT/"infusions.parquet")
vaso_stays=set(inf.loc[inf.cls=="vasopressor","stay_id"])
vent_stays=set(ml.loc[ml.vent_active,"stay_id"])
nf=traj[traj.base_follow==0].copy()
out={}

# ---------- C2: sedation strata ----------
nfx=ml[ml.score<C.OBEYS].copy()    # non-following exams
def rr_cluster(df,flagcol,B=1000):
    g=df.groupby("stay_id")
    cnt=pd.DataFrame({"a_nf":g.apply(lambda d:int((d[flagcol]&(d.score<C.OBEYS)).sum())),
                      "a_n":g.apply(lambda d:int(d[flagcol].sum())),
                      "b_nf":g.apply(lambda d:int(((~d[flagcol])&(d.score<C.OBEYS)).sum())),
                      "b_n":g.apply(lambda d:int((~d[flagcol]).sum()))}).values.astype(float)
    def rr(c):
        a_nf,a_n,b_nf,b_n=c.sum(0); return (a_nf/a_n)/(b_nf/b_n)
    rng=np.random.default_rng(0); base=rr(cnt); bs=[rr(cnt[rng.integers(0,len(cnt),len(cnt))]) for _ in range(B)]
    return round(float(base),3),round(float(np.percentile(bs,2.5)),3),round(float(np.percentile(bs,97.5)),3)
# share of non-following exams by class
out["sedation_strata"]={
  "nonfollow_share_hypnotic":round(float(ml.loc[ml.score<C.OBEYS,"hypnotic"].mean()),3),
  "nonfollow_share_opioid":round(float(ml.loc[ml.score<C.OBEYS,"opioid"].mean()),3),
  "rass_available_frac":round(float(ml["rass"].notna().mean()),3),
  "RR_nonfollow_hypnotic":dict(zip(["RR","lo","hi"],rr_cluster(ml.assign(hypnotic=ml.hypnotic.astype(bool)),"hypnotic"))),
  "RR_nonfollow_opioid":dict(zip(["RR","lo","hi"],rr_cluster(ml.assign(opioid=ml.opioid.astype(bool)),"opioid"))),
}
# deep (RASS<=-4) vs light, among exams with RASS
mr=ml[ml["rass"].notna()].copy(); mr["deep"]=mr["rass"]<=-4
out["sedation_strata"]["nonfollow_share_deep_RASS"]=round(float(mr.loc[mr.deep,"score"].lt(C.OBEYS).mean()),3)
out["sedation_strata"]["nonfollow_share_light_RASS"]=round(float(mr.loc[~mr.deep,"score"].lt(C.OBEYS).mean()),3)
out["sedation_strata"]["RR_nonfollow_deep_vs_light"]=dict(zip(["RR","lo","hi"],rr_cluster(mr,"deep")))
# post-discontinuation: exams OFF hypnotic, recently stopped (<=6h) vs long off (>6h)
off=ml[(~ml.hypnotic)&(ml.hrs_since_hyp_stop.notna())].copy(); off["recent"]=off.hrs_since_hyp_stop<=6
out["sedation_strata"]["nonfollow_recent_stop_<=6h"]=round(float(off.loc[off.recent,"score"].lt(C.OBEYS).mean()),3)
out["sedation_strata"]["nonfollow_long_off_>6h"]=round(float(off.loc[~off.recent,"score"].lt(C.OBEYS).mean()),3)
# ventilation strata
out["sedation_strata"]["nonfollow_share_vent_active"]=round(float(ml.loc[ml.vent_active,"score"].lt(C.OBEYS).mean()),3)
out["sedation_strata"]["nonfollow_share_no_vent"]=round(float(ml.loc[~ml.vent_active,"score"].lt(C.OBEYS).mean()),3)
# CIF in deep-sedation-free stays (never RASS<=-4) as a stricter sensitivity than never-sedated
def build(s):
    t=np.clip(np.where(s.ever_obey==1,s.first_obey_hr,s.los_icu_h).astype(float),0.1,336)
    e=np.where(s.ever_obey==1,1,np.where(s.death_or_hospice==1,2,0)).astype(int); return t,e
deep_stays=set(mr.loc[mr.deep,"stay_id"])
nf_nodeep=nf[~nf.stay_id.isin(deep_stays)]
t,e=build(nf); t2,e2=build(nf_nodeep)
out["sedation_strata"]["cif72_full"]=round(float(aalen_johansen(t,e,[1,2],[72])[1][0]),3)
out["sedation_strata"]["cif72_never_deep_sedation"]=round(float(aalen_johansen(t2,e2,[1,2],[72])[1][0]),3)
out["sedation_strata"]["n_never_deep"]=int(len(nf_nodeep))

# ---------- C4: crossings adjusted for examination frequency ----------
rc=traj[(traj.base_follow==0)&(traj.ever_obey==1)].copy()
rc["age10"]=rc["age"].fillna(rc.age.median())/10
fs=ml.sort_values("hr").groupby("stay_id").first()["hypnotic"].astype(int)
rc["base_sed"]=rc["stay_id"].map(fs).fillna(0).astype(int)
rc["los_days"]=(rc["los_icu_h"]/24).clip(lower=0.5)
rc["cross_per10"]=10*rc["crossings"]/rc["n_motor"]
rc["cross_perday"]=rc["crossings"]/rc["los_days"]
X=pd.get_dummies(rc["phenotype"],prefix="ph").drop(columns=["ph_AIS"]).astype(float)
X["age10"]=rc.age10.values; X["base_sed"]=rc.base_sed.values; X=sm.add_constant(X)
for offname,off in [("exam_offset",np.log(rc.n_motor.values)),("day_offset",np.log(rc.los_days.values))]:
    nb=sm.GLM(rc["crossings"].values,X,family=sm.families.NegativeBinomial(alpha=1.0),offset=off).fit()
    res={v:{"IRR":round(float(np.exp(nb.params[v])),3),"lo":round(float(np.exp(nb.conf_int().loc[v,0])),3),
            "hi":round(float(np.exp(nb.conf_int().loc[v,1])),3),"p":float(nb.pvalues[v])}
         for v in X.columns if v!="const"}
    out[f"negbin_crossings_{offname}"]=res
out["crossings_rate_by_phenotype"]={p:{"per10exam_median":round(float(g.cross_per10.median()),2),
     "perICUday_median":round(float(g.cross_perday.median()),2)} for p,g in rc.groupby("phenotype")}

# ---------- C5: 3-state competing risks (alive-discharge-without-recovery as its own event) ----------
def build3(s):
    t=np.clip(np.where(s.ever_obey==1,s.first_obey_hr,s.los_icu_h).astype(float),0.1,336)
    e=np.where(s.ever_obey==1,1,np.where(s.death_or_hospice==1,2,3)).astype(int); return t,e
t3,e3=build3(nf); r3=aalen_johansen(t3,e3,[1,2,3],[24,72,168,336])
H=["24","72","168","336"]
out["three_state_cif"]={"recovery":dict(zip(H,[round(float(v),3) for v in r3[1]])),
    "death_hospice":dict(zip(H,[round(float(v),3) for v in r3[2]])),
    "alive_discharge_no_recovery":dict(zip(H,[round(float(v),3) for v in r3[3]]))}

# ---------- C6: phenotype co-occurrence + single-phenotype sensitivity ----------
dx=pd.read_csv(C.HOSP/"diagnoses_icd.csv.gz",dtype={"icd_code":str,"icd_version":int})
dx["icd_code"]=dx["icd_code"].str.upper().str.strip()
masks=C.phenotype_masks(dx)
ph_count=pd.DataFrame({n:dx.loc[masks[n]].groupby("hadm_id").size().clip(upper=1) for n in masks}).fillna(0)
nph=ph_count.sum(axis=1)
hadm_multi=set(nph[nph>=2].index)
bi_first=co[(co.phenotype!="comparator")&(co.first_stay)]
multi_stays=set(bi_first.loc[bi_first.hadm_id.isin(hadm_multi),"stay_id"])
out["phenotype_cooccurrence"]={"hadm_with_brain_injury":int((nph>=1).sum()),
    "hadm_multi_phenotype":int(len(hadm_multi)),
    "pct_multi":round(100*len(hadm_multi)/int((nph>=1).sum()),1)}
nf_single=nf[~nf.stay_id.isin(multi_stays)]
ts,es=build(nf_single)
out["phenotype_cooccurrence"]["n_single_phenotype_nonfollowers"]=int(len(nf_single))
out["phenotype_cooccurrence"]["cif72_single_only"]=round(float(aalen_johansen(ts,es,[1,2],[72])[1][0]),3)
out["phenotype_cooccurrence"]["cif72_all"]=round(float(aalen_johansen(t,e,[1,2],[72])[1][0]),3)

# ---------- C7: fuller exploratory discharge-home model ----------
d=rc.copy()
d["discharge_home"]=d["discharge_location"].astype(str).str.upper().isin(["HOME","HOME HEALTH CARE"]).astype(int)
d["vent"]=d["stay_id"].isin(vent_stays).astype(int); d["vaso"]=d["stay_id"].isin(vaso_stays).astype(int)
d["los10d"]=(d["los_icu_h"]/240)
Xc=pd.get_dummies(d["phenotype"],prefix="ph").drop(columns=["ph_AIS"]).astype(float)
Xc["crossings"]=d.crossings.values; Xc["age10"]=d.age10.values; Xc["vaso"]=d.vaso.values
Xc["sed_frac"]=d.sed_frac.values; Xc["los10d"]=d.los10d.values
def logit_or(Xin,y,key="crossings"):
    Xi=sm.add_constant(Xin); r=sm.Logit(y,Xi).fit(disp=0)
    return {"OR":round(float(np.exp(r.params[key])),3),"lo":round(float(np.exp(r.conf_int().loc[key,0])),3),
            "hi":round(float(np.exp(r.conf_int().loc[key,1])),3),"p":float(r.pvalues[key])}
out["discharge_home_crossing_OR"]={
  "without_vent_fulladj":logit_or(Xc,d.discharge_home.values),
  "with_vent_fulladj":logit_or(Xc.assign(vent=d.vent.values),d.discharge_home.values)}

# ---------- C9: PH test + missingness + bootstrap level ----------
PH=["AIS","TBI","ICH","SAH","SDH","anoxic"]
nf2=nf.copy(); nf2["age10"]=nf2.age.fillna(nf2.age.median())/10; nf2["female"]=(nf2.gender=="F").astype(int)
nf2["base_sed"]=nf2["stay_id"].map(fs).fillna(0).astype(int); nf2["vent"]=nf2["stay_id"].isin(vent_stays).astype(int)
for p in PH[1:]: nf2[f"ph_{p}"]=(nf2.phenotype==p).astype(int)
COV=[f"ph_{p}" for p in PH[1:]]+["age10","female","base_sed","vent"]
nf2["t"]=np.clip(np.where(nf2.ever_obey==1,nf2.first_obey_hr,nf2.los_icu_h).astype(float),0.1,336)
nf2["rec"]=((nf2.ever_obey==1)&(nf2.first_obey_hr<=336)).astype(int)
dd=nf2[["t","rec"]+COV].dropna()
cph=CoxPHFitter(penalizer=0.001).fit(dd,"t","rec")
zph=proportional_hazard_test(cph,dd,time_transform="rank")
out["ph_test"]={"global_p":round(float(zph.summary["p"].min()),4),
                "n_covariates_p_lt_05":int((zph.summary["p"]<0.05).sum()),
                "note":"departures handled by reporting cause-specific and Fine-Gray estimates as time-averaged hazards"}
out["missingness"]={"rass_within_2h_frac":round(float(ml["rass"].notna().mean()),3),
    "baseline_exam_within_12h_frac":round(float(traj["has_baseline_exam"].mean()),3),
    "n_without_baseline_window":int((traj["has_baseline_exam"]==0).sum())}
out["nmb_excluded_primary_headline"]={"eligible":int(len(traj)),"nonfollowers":int(len(nf)),
    "ever_obey_pct":round(100*float((nf.ever_obey==1).mean()),1),
    "transient_pct":round(100*float(traj.loc[(traj.base_follow==0)&(traj.ever_obey==1),"transient_first"].mean()),1),
    "cif72":round(float(aalen_johansen(t,e,[1,2],[72])[1][0]),3)}

json.dump(out,open(C.INT/"revision_digest.json","w"),indent=2)
print(json.dumps(out,indent=2)[:3000])
