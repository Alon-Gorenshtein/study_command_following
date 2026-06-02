import sys; sys.path.insert(0,"code")
import pandas as pd, config as C
ie = pd.read_csv(C.ICU/"inputevents.csv.gz",
                 usecols=["stay_id","starttime","endtime","itemid"],
                 dtype={"stay_id":"Int64","itemid":"Int64"})
ie = ie[ie["itemid"].isin(C.INPUT_ITEMIDS)].copy()
def cls(i): return "sedative" if i in C.SEDATIVES else "nmb" if i in C.NMB else "vasopressor"
def lab(i): return C.SEDATIVES.get(i) or C.NMB.get(i) or C.VASOPRESSORS.get(i)
ie["cls"]=ie["itemid"].map(cls); ie["label"]=ie["itemid"].map(lab)
ie["starttime"]=pd.to_datetime(ie["starttime"]); ie["endtime"]=pd.to_datetime(ie["endtime"])
ie=ie.dropna(subset=["stay_id","starttime","endtime"]).astype({"stay_id":"int64"})
ie.to_parquet(C.INT/"infusions.parquet",index=False)
print("infusion intervals:",len(ie),"| cls:",ie["cls"].value_counts().to_dict(),
      "| sedative stays:", ie[ie.cls=='sedative'].stay_id.nunique())
