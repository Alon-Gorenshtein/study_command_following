import sys; sys.path.insert(0,"code")
import json, pandas as pd, config as C
from statsmodels.stats.multitest import multipletests

aim1=json.load(open(C.INT/"aim1.json"))
aim2=json.load(open(C.INT/"aim2.json"))
aim3=json.load(open(C.INT/"aim3.json"))
aim4=json.load(open(C.INT/"aim4.json"))

# primary family of p-values
fam=[]
for ph,v in aim1["perm_72h_vs_AIS"].items():
    fam.append((f"cif72_{ph}_vs_AIS", v["p"]))
fam.append(("phenotype_transient_chi2", aim2["phenotype_transient_chi2"]["p"]))
fam.append(("phenotype_crossings_kw", aim2["phenotype_crossings_kw"]["p"]))
fam.append(("home_per_crossing", aim2["home_per_crossing_OR"]["p"]))
names=[a for a,_ in fam]; ps=[b for _,b in fam]
rej,padj,_,_=multipletests(ps,method="fdr_bh")
bh={n:{"p_raw":round(float(p),5),"p_bh":round(float(pa),5),"sig":bool(r)}
    for n,p,pa,r in zip(names,ps,padj,rej)}

digest={"bh_adjusted":bh,
  "effect_sizes":{
    "cif_obey_72h_overall":aim1["overall"]["cif_obey"]["72"],
    "median_first_obey_h":aim1["overall"]["median_first_obey_h"],
    "transient_first_pct":aim2["transient_first"],
    "in_and_out_pct":aim2["in_and_out"],
    "crossings_median":aim2["crossings_median"],
    "phenotype_transient_cramerV":aim2["phenotype_transient_chi2"]["cramer_v"],
    "phenotype_crossings_eps2":aim2["phenotype_crossings_kw"]["epsilon_sq"],
    "home_per_crossing_OR":aim2["home_per_crossing_OR"],
    "RR_nonfollow_sed":aim3["RR_nonfollow_sed_vs_not"],
    "RD_nonfollow_sed":aim3["RD_nonfollow_sed_vs_not"],
    "never_sedated_cif72":aim3["never_sedated"],
    "model_AUROC":aim4["model_AUROC"],"baseline_AUROC":aim4["baseline_AUROC"],
    "delta_auc":aim4["delta_auc"]},
  "threshold":"P < .05 two-sided, Benjamini-Hochberg across the primary family"}
json.dump(digest,open(C.PROJ/"output"/"stats_digest.json","w"),indent=2)
print(json.dumps(bh,indent=2))
