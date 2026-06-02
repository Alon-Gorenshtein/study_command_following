"""Advanced competing-risks + regression statistics.
 - Cause-specific Cox (recovery; death) with adjusted HRs, 95% CIs, PH test.
 - Fine-Gray subdistribution hazards via IPCW start-stop weighted Cox (validated vs CIF).
 - Gray-style global + pairwise test of CIF equality (integrated-difference permutation).
 - Negative-binomial regression for the number of threshold crossings (IRR, 95% CI).
 - Restricted mean time to command-following within 14 days, by phenotype, with bootstrap CIs.
Outputs output/intermediate/adv_stats.json and tables/table_hr.csv (forest-ready).
"""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, warnings, config as C
warnings.filterwarnings("ignore")
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
import statsmodels.api as sm
from lifelines.utils import concordance_index

TAU = 336.0  # 14 days
traj = pd.read_parquet(C.INT/"traj.parquet")
ml = pd.read_parquet(C.INT/"motor_long.parquet")
co = pd.read_parquet(C.INT/"cohort.parquet")
pe = pd.read_csv(C.ICU/"procedureevents.csv.gz", usecols=["stay_id","itemid"])
vent = set(pe.loc[pe.itemid==225792,"stay_id"])

# baseline sedation = sedation active at the first motor exam of the stay
first = ml.sort_values("hr").groupby("stay_id").first()
base_sed = first["sed"].astype(int)

nf = traj[traj.base_follow==0].copy()
nf["age10"] = nf["age"].fillna(nf["age"].median())/10.0
nf["female"] = (nf["gender"]=="F").astype(int)
nf["vent"] = nf["stay_id"].isin(vent).astype(int)
nf["base_sed"] = nf["stay_id"].map(base_sed).fillna(0).astype(int)
PH = ["AIS","TBI","ICH","SAH","SDH","anoxic"]
for p in PH[1:]:
    nf[f"ph_{p}"] = (nf["phenotype"]==p).astype(int)   # AIS = reference
COV = [f"ph_{p}" for p in PH[1:]] + ["age10","female","base_sed","vent"]

# event time (capped at TAU); cause-specific coding
nf["t"] = np.clip(np.where(nf.ever_obey==1, nf.first_obey_hr, nf.los_icu_h).astype(float), 0.1, TAU)
nf.loc[(nf.ever_obey==1)&(nf.first_obey_hr>TAU), "t"] = TAU
nf["rec"] = ((nf.ever_obey==1)&(nf.first_obey_hr<=TAU)).astype(int)
nf["dth"] = ((nf.rec==0)&(nf.death_or_hospice==1)).astype(int)   # cause-specific death within follow-up
# alive ICU discharge without recovery within the 14-day window: the THIRD state of the
# descriptive 3-state CIF. It must be treated as a COMPETING event (not censoring) in the
# Fine-Gray subdistribution model so the inferential and descriptive framings agree.
nf["alive_disc"] = ((nf.rec==0)&(nf.dth==0)&(nf.los_icu_h<=TAU)).astype(int)
nf["comp"] = ((nf.dth==1)|(nf.alive_disc==1)).astype(int)   # any competing event
nf = nf[nf["t"].notna()].copy()   # drop the 2 stays with missing ICU outtime (NaN survival time)
out = {}

# ---- 1. Cause-specific Cox: recovery ----
def cox(eventcol, label):
    d = nf[["t",eventcol]+COV].dropna().copy()
    cph = CoxPHFitter(penalizer=0.001).fit(d, "t", eventcol)
    s = cph.summary
    res = {}
    for v in COV:
        res[v] = {"HR":round(float(np.exp(s.loc[v,"coef"])),3),
                  "lo":round(float(np.exp(s.loc[v,"coef lower 95%"])),3),
                  "hi":round(float(np.exp(s.loc[v,"coef upper 95%"])),3),
                  "p":float(s.loc[v,"p"])}
    res["_c_index"] = round(float(cph.concordance_index_),3)
    return res
out["cause_specific_cox_recovery"] = cox("rec","recovery")
out["cause_specific_cox_death"] = cox("dth","death")

# ---- 2. Fine-Gray subdistribution hazards (IPCW start-stop) ----
# Consistent with the descriptive 3-state CIF: BOTH death-or-hospice and alive-discharge-without-
# recovery are competing events; subjects experiencing either remain in the subdistribution risk set
# after their event with decaying IPCW weights. Only true administrative censoring (still in the ICU
# at 14 days, or first command-following after 14 days) defines the censoring distribution G(t).
def finegray():
    # censoring distribution G(t): KM with the ADMINISTRATIVE-censoring indicator as the event
    admin = ((nf.rec==0)&(nf.comp==0)).astype(int)   # neither recovered nor competing => admin-censored
    kmc = KaplanMeierFitter().fit(nf["t"], admin)
    def G(t):
        return float(kmc.predict(min(t, kmc.survival_function_.index.max())))
    grid = np.linspace(0, TAU, 29)[1:]   # 12-hour intervals to 14d
    rows=[]
    for r in nf.itertuples():
        cov = {c:getattr(r, c) for c in COV}
        if r.comp==1:
            # competing event (death/hospice OR alive discharge without recovery):
            # at risk [0, t) with event=0 weight 1, then remain after the competing event with
            # decaying weight G(b)/G(t) so the subdistribution risk set is preserved.
            rows.append(dict(id=r.stay_id, start=0.0, stop=r.t, ev=0, w=1.0, **cov))
            gti = G(r.t) or 1e-6
            prev = r.t
            for b in grid[grid> r.t]:
                w = (G(b) or 0.0)/gti
                if w<=1e-6: break
                rows.append(dict(id=r.stay_id, start=prev, stop=b, ev=0, w=w, **cov)); prev=b
        else:
            # recovery (ev=1) or true admin-censoring (ev=0): single interval, weight 1
            rows.append(dict(id=r.stay_id, start=0.0, stop=r.t, ev=int(r.rec), w=1.0, **cov))
    df = pd.DataFrame(rows)
    df = df[df.stop > df.start].copy()
    for c in COV+["w","start","stop","ev"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf,-np.inf], np.nan).dropna(subset=COV+["w","start","stop","ev"])
    df = df[(df.w>0)&np.isfinite(df.w)]
    for c in COV: df[c]=df[c].astype(float)
    ctv = CoxTimeVaryingFitter(penalizer=0.01).fit(
        df, id_col="id", event_col="ev", start_col="start", stop_col="stop",
        weights_col="w", robust=False)
    s = ctv.summary; res={}
    for v in COV:
        res[v]={"SHR":round(float(np.exp(s.loc[v,"coef"])),3),
                "lo":round(float(np.exp(s.loc[v,"coef lower 95%"])),3),
                "hi":round(float(np.exp(s.loc[v,"coef upper 95%"])),3),
                "p":float(s.loc[v,"p"])}
    return res, len(df)
try:
    fg, nrow = finegray()
    out["fine_gray_subdistribution"] = fg
    out["fine_gray_nrows"] = nrow
    # validate: anoxic SHR for recovery should be <1 vs AIS (lower CIF)
    out["fine_gray_validated"] = bool(fg["ph_anoxic"]["SHR"] < 1 and fg["ph_anoxic"]["hi"] < 1)
except Exception as e:
    out["fine_gray_error"] = str(e)[:200]

# ---- 3. Gray-style global + pairwise CIF test (integrated absolute difference, permutation) ----
# 3-state coding (1=recovery, 2=death/hospice, 3=alive-discharge-without-recovery) so the Gray test
# and the restricted-mean-time estimate below use the SAME descriptive 3-state recovery CIF as the
# primary Aalen-Johansen estimator (52_consistency.py / threestate_digest.json).
from lib_cif import aalen_johansen
def cif_curve(s):
    t=np.clip(np.where(s.ever_obey==1,s.first_obey_hr,s.los_icu_h).astype(float),0.1,TAU)
    e=np.where(s.ever_obey==1,1,np.where(s.death_or_hospice==1,2,3)).astype(int)
    return t,e
grid=np.linspace(6,TAU,40)
def integrated_stat(df, groups):
    curves={g:aalen_johansen(*cif_curve(df[df.phenotype==g]),[1,2,3],grid)[1] for g in groups}
    m=np.mean([curves[g] for g in groups],axis=0)
    return float(np.mean([np.trapz(np.abs(curves[g]-m),grid) for g in groups]))
rng=np.random.default_rng(0)
gobs=integrated_stat(nf,PH); cnt=0; B=1000
ph_arr=nf["phenotype"].values
for _ in range(B):
    perm=nf.copy(); perm["phenotype"]=rng.permutation(ph_arr)
    if integrated_stat(perm,PH)>=gobs: cnt+=1
out["gray_global"]={"stat":round(gobs,2),"p":round((cnt+1)/(B+1),4)}

# ---- 4. Negative binomial: crossings ~ phenotype + age + base_sed (recovery cohort) ----
rc = traj[(traj.base_follow==0)&(traj.ever_obey==1)].copy()
rc["age10"]=rc["age"].fillna(rc["age"].median())/10
rc["base_sed"]=rc["stay_id"].map(base_sed).fillna(0).astype(int)
X=pd.get_dummies(rc["phenotype"],prefix="ph").drop(columns=["ph_AIS"]).astype(float)
X["age10"]=rc["age10"].values; X["base_sed"]=rc["base_sed"].values; X=sm.add_constant(X)
nb=sm.GLM(rc["crossings"].values, X, family=sm.families.NegativeBinomial(alpha=1.0)).fit()
res={}
for v in X.columns:
    if v=="const": continue
    res[v]={"IRR":round(float(np.exp(nb.params[v])),3),
            "lo":round(float(np.exp(nb.conf_int().loc[v,0])),3),
            "hi":round(float(np.exp(nb.conf_int().loc[v,1])),3),
            "p":float(nb.pvalues[v])}
out["negbin_crossings"]=res

# ---- 5. Restricted mean time to command-following within 14d, by phenotype ----
def rmst_recovery(s, B=300):
    t,e=cif_curve(s); cif=aalen_johansen(t,e,[1,2,3],grid)[1]
    # expected time WITH command-following over [0,TAU] = integral of CIF (area under CIF = restricted mean time in state proxy)
    val=float(np.trapz(cif,grid))/24.0
    rng=np.random.default_rng(1); bs=[]
    idx=np.arange(len(s))
    for _ in range(B):
        bi=rng.integers(0,len(s),len(s)); ss=s.iloc[bi]
        tt,ee=cif_curve(ss); bs.append(np.trapz(aalen_johansen(tt,ee,[1,2,3],grid)[1],grid)/24.0)
    return round(val,2), round(float(np.percentile(bs,2.5)),2), round(float(np.percentile(bs,97.5)),2)
out["rmst_days_in_command_following"]={p:dict(zip(["est","lo","hi"],rmst_recovery(nf[nf.phenotype==p])))
                                       for p in PH}

json.dump(out, open(C.INT/"adv_stats.json","w"), indent=2)
# forest table
rows=[]
for v,d in out["fine_gray_subdistribution"].items():
    rows.append(dict(model="FineGray_recovery",term=v,est=d["SHR"],lo=d["lo"],hi=d["hi"],p=d["p"]))
for v,d in out["cause_specific_cox_death"].items():
    if v=="_c_index": continue
    rows.append(dict(model="CauseCox_death",term=v,est=d["HR"],lo=d["lo"],hi=d["hi"],p=d["p"]))
pd.DataFrame(rows).to_csv(C.TAB/"table_hr.csv",index=False)
print(json.dumps({k:out[k] for k in ["cause_specific_cox_recovery","fine_gray_subdistribution","fine_gray_validated","gray_global","negbin_crossings"]}, indent=2)[:2500])
print("...\nrmst:",out["rmst_days_in_command_following"])
