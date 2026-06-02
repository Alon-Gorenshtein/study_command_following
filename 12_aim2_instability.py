import sys; sys.path.insert(0,"code")
import pandas as pd, numpy as np, json, config as C
from scipy.stats import chi2_contingency, kruskal
from statsmodels.stats.proportion import proportion_confint
import statsmodels.api as sm

t=pd.read_parquet(C.INT/"traj.parquet")
# instability of RECOVERY: initial non-followers who reach command-following at least once
# (baseline followers were never unresponsive, so including them dilutes the recovery signal)
r=t[(t.base_follow==0)&(t.ever_obey==1)].copy()
r["in_and_out"]=(r["crossings"]>=2).astype(int)
r["discharge_home"]=r["discharge_location"].astype(str).str.upper().isin(
    ["HOME","HOME HEALTH CARE"]).astype(int)

def wilson(k,n):
    lo,hi=proportion_confint(k,n,method="wilson"); return round(100*k/n,1),round(100*lo,1),round(100*hi,1)

out={"n_reachers":int(len(r))}
for nm,col in [("transient_first","transient_first"),("sustained","sustained"),("in_and_out","in_and_out")]:
    k=int(r[col].sum()); out[nm]=dict(zip(["pct","lo","hi"],wilson(k,len(r))))
out["crossings_median"]=float(r["crossings"].median())
out["crossings_mean"]=round(float(r["crossings"].mean()),2)
out["crossings_p90"]=float(r["crossings"].quantile(.9))

# phenotype differences: transient (categorical) chi2 + Cramer V; crossings (continuous) KW + eps^2
ct=pd.crosstab(r["phenotype"],r["transient_first"])
chi2,pchi,dof,_=chi2_contingency(ct)
nN=ct.values.sum(); k=min(ct.shape)-1
cramerv=float(np.sqrt(chi2/(nN*k))) if k>0 else float("nan")
out["phenotype_transient_chi2"]={"chi2":round(float(chi2),2),"p":float(pchi),"cramer_v":round(cramerv,3)}
groups=[r.loc[r.phenotype==p,"crossings"].values for p in r.phenotype.unique()]
H,pk=kruskal(*groups); kk=len(groups)
eps2=(H-kk+1)/(len(r)-kk)
out["phenotype_crossings_kw"]={"H":round(float(H),2),"p":float(pk),"epsilon_sq":round(float(eps2),3)}

# fluctuation burden ~ discharge home (logistic OR, 95% CI); ventilation (mediator) excluded
d=r.dropna(subset=["age"]).copy()
X=pd.get_dummies(d["phenotype"],prefix="ph",drop_first=True).astype(float)
X["crossings"]=d["crossings"].astype(float); X["age"]=d["age"].astype(float)
X=sm.add_constant(X); y=d["discharge_home"].astype(float)
res=sm.Logit(y,X).fit(disp=0)
or_=float(np.exp(res.params["crossings"])); ci=np.exp(res.conf_int().loc["crossings"]).values
out["home_per_crossing_OR"]={"OR":round(or_,3),"lo":round(float(ci[0]),3),"hi":round(float(ci[1]),3),
                             "p":round(float(res.pvalues["crossings"]),4)}
# table
tab=r.groupby("phenotype").agg(n=("stay_id","size"),
    transient_pct=("transient_first",lambda x:round(100*x.mean(),1)),
    sustained_pct=("sustained",lambda x:round(100*x.mean(),1)),
    inout_pct=("in_and_out",lambda x:round(100*x.mean(),1)),
    crossings_med=("crossings","median")).reset_index()
tab.to_csv(C.TAB/"table_instability.csv",index=False)
json.dump(out,open(C.INT/"aim2.json","w"),indent=2)
print(json.dumps(out,indent=2))
