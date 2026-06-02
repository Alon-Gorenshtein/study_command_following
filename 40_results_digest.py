import sys; sys.path.insert(0,"code")
import json, pandas as pd, config as C

co=pd.read_parquet(C.INT/"cohort.parquet")
t=pd.read_parquet(C.INT/"traj.parquet")
aim1=json.load(open(C.INT/"aim1.json")); aim2=json.load(open(C.INT/"aim2.json"))
aim3=json.load(open(C.INT/"aim3.json")); aim4=json.load(open(C.INT/"aim4.json"))

nf=t[t.base_follow==0]
digest={
 "cohort":{
   "icu_stays_total":int(len(co)),
   "brain_injury_first_stays":int(((co.phenotype!="comparator")&co.first_stay).sum()),
   "eligible_ge3_motor":int(len(t)),
   "phenotype_counts":t.phenotype.value_counts().to_dict(),
   "baseline_nonfollowers":int(len(nf)),
   "baseline_followers":int((t.base_follow==1).sum()),
   "ever_obey_among_nonfollowers":int((nf.ever_obey==1).sum()),
   "ever_obey_pct":round(100*float((nf.ever_obey==1).mean()),1),
 },
 "aim1":aim1,"aim2":aim2,"aim3":aim3,"aim4":aim4,
}
json.dump(digest,open(C.PROJ/"output"/"results_digest.json","w"),indent=2)
print("results_digest keys:",list(digest.keys()))
print("cohort:",json.dumps(digest["cohort"],indent=2))
