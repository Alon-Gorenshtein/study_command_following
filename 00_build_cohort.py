import sys; sys.path.insert(0, "code")
import pandas as pd, numpy as np, config as C

icu = pd.read_csv(C.ICU/"icustays.csv.gz")
pat = pd.read_csv(C.HOSP/"patients.csv.gz")
adm = pd.read_csv(C.HOSP/"admissions.csv.gz")
dx  = pd.read_csv(C.HOSP/"diagnoses_icd.csv.gz", dtype={"icd_code":str,"icd_version":int})

dx["icd_code"] = dx["icd_code"].str.upper().str.strip()
masks = C.phenotype_masks(dx)
ph = pd.DataFrame({"hadm_id": dx["hadm_id"]})
for name in C.PHENOTYPE_PRIORITY:            # low->high; last assignment wins
    hadms = dx.loc[masks[name], "hadm_id"].unique()
    ph.loc[ph["hadm_id"].isin(hadms), "phenotype"] = name
hadm_ph = ph.dropna(subset=["phenotype"]).drop_duplicates("hadm_id").set_index("hadm_id")["phenotype"]

co = icu.merge(pat[["subject_id","gender","anchor_age","dod"]], on="subject_id", how="left")
co = co.merge(adm[["hadm_id","admittime","dischtime","deathtime","hospital_expire_flag",
                   "discharge_location","race","insurance","language","marital_status"]],
              on="hadm_id", how="left")
co["age"] = co["anchor_age"]
co["phenotype"] = co["hadm_id"].map(hadm_ph).fillna("comparator")
co = co[co["age"] >= 18].copy()
co["intime"] = pd.to_datetime(co["intime"]); co["outtime"] = pd.to_datetime(co["outtime"])
co = co.sort_values(["hadm_id","intime"])
# first ICU stay of each HOSPITALIZATION (avoids within-admission clustering across ICU transfers,
# while retaining each brain-injury admission regardless of a patient's earlier non-brain admissions)
co["first_stay"] = ~co.duplicated("hadm_id", keep="first")
co.to_parquet(C.INT/"cohort.parquet", index=False)
print("cohort rows:", len(co), "| brain-injury first-stays:",
      int(((co.phenotype!="comparator") & co.first_stay).sum()))
print(co[co.first_stay & (co.phenotype!="comparator")].phenotype.value_counts().to_string())
