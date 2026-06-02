import sys; sys.path.insert(0,"code")
import pandas as pd, numpy as np, config as C

co=pd.read_parquet(C.INT/"cohort.parquet")
t=pd.read_parquet(C.INT/"traj.parquet")
ch=pd.read_parquet(C.INT/"chart.parquet")
inf=pd.read_parquet(C.INT/"infusions.parquet")
# mechanical ventilation flag from procedureevents invasive ventilation (225792);
# the chartevents flag 226260 is absent in this release.
pe=pd.read_csv(C.ICU/"procedureevents.csv.gz", usecols=["stay_id","itemid"])
vent_stays=set(pe.loc[pe.itemid==225792,"stay_id"].unique())
sed_stays=set(inf.loc[inf.cls=="sedative","stay_id"].unique())

d=t.copy()
d["female"]=(d["gender"]=="F").astype(int)
d["vent"]=d["stay_id"].isin(vent_stays).astype(int)
d["anysed"]=d["stay_id"].isin(sed_stays).astype(int)
d["home"]=d["discharge_location"].astype(str).str.upper().isin(["HOME","HOME HEALTH CARE"]).astype(int)

def med_iqr(x): return f"{x.median():.0f} ({x.quantile(.25):.0f}-{x.quantile(.75):.0f})"
def row(g):
    return pd.Series({
        "No. of patients":len(g),
        "Age, median (IQR), y":med_iqr(g["age"]),
        "Female, %":round(100*g["female"].mean(),1),
        "Mechanically ventilated, %":round(100*g["vent"].mean(),1),
        "Any continuous sedation, %":round(100*g["anysed"].mean(),1),
        "Motor exams, median (IQR), No.":med_iqr(g["n_motor"]),
        "Not following at admission, %":round(100*(g["base_follow"]==0).mean(),1),
        "In-hospital mortality, %":round(100*g["hospital_expire_flag"].mean(),1),
        "Discharged home, %":round(100*g["home"].mean(),1)})
# abbreviated column headers to avoid wrapping in the rendered table (expanded in the caption)
PHLAB={"AIS":"AIS","TBI":"TBI","ICH":"ICH","SAH":"SAH","SDH":"SDH","anoxic":"Anoxic"}
order=[p for p in C.PHENOTYPE_PRIORITY if p in d.phenotype.unique()]
tab=d.groupby("phenotype").apply(row, include_groups=False).reindex(order)
tab.index=[PHLAB.get(p,p) for p in tab.index]
tab.loc["Overall"]=row(d)
tab.index.name="Characteristic"
tab.T.to_csv(C.TAB/"table1.csv")   # transpose: characteristics as rows, phenotypes as columns
print(tab.T.to_string())
