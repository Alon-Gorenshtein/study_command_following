"""Small local LLM as a zero-shot bedside-flowsheet reader (Qwen3.5-4B via ollama).
Serializes each patient's first-24h neurological examination flowsheet to text and asks the model for
the probability of SUSTAINED command-following before discharge. Evaluated on a held-out random sample
against the gradient-boosted tabular model and the deep temporal model on the SAME patients.
Framed as an LLM-evaluation measurement: can a generalist small model read a neuro flowsheet?
Outputs intermediate/llm.json, intermediate/llm_preds.parquet.
"""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, urllib.request, re, config as C
from sklearn.metrics import roc_auc_score, brier_score_loss

MODEL = "qwen3.5:4b"
N_SAMPLE = 700
PHEN = {"AIS":"acute ischemic stroke","TBI":"traumatic brain injury","ICH":"intracerebral hemorrhage",
        "SAH":"subarachnoid hemorrhage","SDH":"subdural hemorrhage","anoxic":"anoxic-ischemic brain injury"}
MOTOR = {6:"obeys commands",5:"localizes to pain",4:"flexion-withdrawal",3:"abnormal flexion",
         2:"abnormal extension",1:"no motor response"}

ml = pd.read_parquet(C.INT/"motor_long.parquet").sort_values(["stay_id","hr"])
traj = pd.read_parquet(C.INT/"traj.parquet")
nf = traj[(traj.base_follow==0)&(traj.los_icu_h>=24)].copy()
rng = np.random.default_rng(7)
samp = nf.sample(min(N_SAMPLE,len(nf)), random_state=7)
by = {s:g for s,g in ml[(ml.hr>=-2)&(ml.hr<=24)].groupby("stay_id")}

def flowsheet(r):
    g = by.get(r.stay_id)
    lines=[]
    for e in g.itertuples():
        tag = " (during continuous sedation)" if e.sed else ""
        lines.append(f"  hour {e.hr:4.1f}: motor response = {MOTOR.get(int(e.score),'?')}{tag}")
    return (f"Patient: {int(round(r.age))}-year-old with {PHEN[r.phenotype]}, intensive care unit.\n"
            f"At admission the patient was NOT following commands. Serial bedside motor examinations over "
            f"the first 24 hours:\n" + "\n".join(lines))

SYS = ("You are a neurocritical care physician estimating recovery of consciousness. "
       "Command-following (obeys commands) is the bedside marker of recovered consciousness. "
       "Sustained command-following means the patient reaches and maintains command-following through "
       "discharge, rather than following once and losing it. Judge how sedation, the trend of the motor "
       "exam, and the injury type bear on the chance of sustained recovery.")

def ask(prompt):
    body = json.dumps({"model":MODEL,"system":SYS,
        "prompt":prompt+"\n\nWhat is the probability (0 to 100) that this patient will achieve SUSTAINED "
        "command-following before discharge? Calibrate across the full 0-100 range. Answer with ONLY an "
        "integer from 0 to 100.\n/no_think",
        "stream":False,"think":False,
        "options":{"temperature":0.0,"num_predict":24,"top_p":1.0}}).encode()
    req=urllib.request.Request("http://localhost:11434/api/generate",data=body,
        headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=120) as r:
        txt=json.load(r).get("response","")
    m=re.search(r"\d{1,3}", txt)
    if not m: return None
    return max(0,min(100,int(m.group())))/100.0

preds=[]; ys=[]; ids=[]; fails=0
for i,r in enumerate(samp.itertuples()):
    try:
        p=ask(flowsheet(r))
    except Exception:
        p=None
    if p is None: p=0.5; fails+=1
    preds.append(p); ys.append(int(r.sustained)); ids.append(r.stay_id)
    if (i+1)%50==0: print(f"  {i+1}/{len(samp)} done (fails={fails})", flush=True)
preds=np.array(preds); ys=np.array(ys)

def auc_ci(y,p,B=1000,seed=0):
    rng=np.random.default_rng(seed); n=len(y); a=[]
    for _ in range(B):
        j=rng.integers(0,n,n)
        if len(np.unique(y[j]))<2: continue
        a.append(roc_auc_score(y[j],p[j]))
    return roc_auc_score(y,p), float(np.percentile(a,2.5)), float(np.percentile(a,97.5))
auc,lo,hi=auc_ci(ys,preds)

# compare to GBM and DL on the SAME sampled patients
gbm=pd.read_parquet(C.INT/"oof_preds.parquet").set_index("stay_id")["p_model"]
dl =pd.read_parquet(C.INT/"oof_dl.parquet").set_index("stay_id")["p_dl"]
df=pd.DataFrame({"stay_id":ids,"y":ys,"p_llm":preds}).set_index("stay_id")
df["p_gbm"]=gbm.reindex(df.index); df["p_dl"]=dl.reindex(df.index)
comp={}
for name in ["p_gbm","p_dl"]:
    d=df.dropna(subset=[name])
    comp[name.replace("p_","")+"_auc_same_sample"]=round(float(roc_auc_score(d.y,d[name])),3)
comp["llm_auc_same_sample"]=round(float(roc_auc_score(df.y,df.p_llm)),3)

out={"model":MODEL,"n":int(len(ys)),"unparseable":int(fails),
     "llm_auc":round(auc,3),"lo":round(lo,3),"hi":round(hi,3),
     "llm_brier":round(float(brier_score_loss(ys,preds)),3),
     "prevalence_sustained":round(float(ys.mean()),3),"same_sample_comparison":comp}
df.reset_index().to_parquet(C.INT/"llm_preds.parquet",index=False)
json.dump(out,open(C.INT/"llm.json","w"),indent=2)
print(json.dumps(out,indent=2))
