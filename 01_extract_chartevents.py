import sys; sys.path.insert(0,"code")
import subprocess, csv, os, pandas as pd, config as C
SRC = str(C.ICU/"chartevents.csv.gz"); OUT = str(C.INT/"chart.parquet"); tmp = OUT+".tsv"
ids = ",".join(str(i) for i in sorted(C.CHART_ITEMIDS))
# chartevents cols: 1 subject,2 hadm,3 stay,4 caregiver,5 charttime,6 storetime,7 itemid,8 value,9 valuenum
awk = (r'BEGIN{split("%s",a,",");for(i in a)w[a[i]]=1} NR==1{next} '
       r'($7 in w){print $1"\t"$3"\t"$5"\t"$7"\t"$8"\t"$9}') % ids
print("streaming chartevents (~10-15 min)...", flush=True)
r = subprocess.run(f'gzcat "{SRC}" | LC_ALL=C awk -F, \'{awk}\' > "{tmp}"', shell=True,
                   capture_output=True, text=True)
assert r.returncode==0, r.stderr[:500]
df = pd.read_csv(tmp, sep="\t", header=None, dtype=str, quoting=csv.QUOTE_NONE,
                 on_bad_lines="skip", names=["subject_id","stay_id","charttime","itemid","value","valuenum"])
for c in ("subject_id","stay_id","itemid"): df[c]=pd.to_numeric(df[c],errors="coerce")
df["valuenum"]=pd.to_numeric(df["valuenum"],errors="coerce")
df["charttime"]=pd.to_datetime(df["charttime"],errors="coerce")
df=df.dropna(subset=["stay_id","itemid","charttime"]).astype({"stay_id":"int64","itemid":"int64"})
df.to_parquet(OUT,index=False); os.remove(tmp)
print("chart rows:", len(df)); print(df["itemid"].value_counts().to_string())
