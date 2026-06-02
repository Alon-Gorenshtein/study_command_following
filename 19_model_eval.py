"""Model evaluation + comparison for the three AI approaches (gradient boosting, deep GRU, local LLM).
Computes ROC, PR-AUC, calibration (10-bin + intercept/slope), decision-curve net benefit, and
operating-point metrics; assembles a comparison table and curve arrays for the figure.
Outputs intermediate/model_eval.json and tables/table_models.csv."""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, config as C
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

gbm=pd.read_parquet(C.INT/"oof_preds.parquet")[["stay_id","y","p_model"]].rename(columns={"p_model":"p"})
dl =pd.read_parquet(C.INT/"oof_dl.parquet").rename(columns={"p_dl":"p"})
preds={"Gradient boosting":gbm,"Deep temporal (GRU)":dl}
try:
    llm=pd.read_parquet(C.INT/"llm_preds.parquet")[["stay_id","y","p_llm"]].rename(columns={"p_llm":"p"})
    preds["Local LLM (Qwen3.5-4B)"]=llm
except Exception as e:
    print("LLM preds not available:",e)

def cal_slope_intercept(y,p):
    p=np.clip(p,1e-4,1-1e-4); lo=np.log(p/(1-p)).reshape(-1,1)
    lr=LogisticRegression(C=1e6,solver="lbfgs").fit(lo,y)
    return float(lr.coef_[0,0]), float(lr.intercept_[0])

def net_benefit(y,p,th):
    tp=np.sum((p>=th)&(y==1)); fp=np.sum((p>=th)&(y==0)); n=len(y)
    return tp/n - fp/n*(th/(1-th))

def auc_ci(y,p,B=1000,seed=0):
    rng=np.random.default_rng(seed); n=len(y); a=[]
    for _ in range(B):
        i=rng.integers(0,n,n)
        if len(np.unique(y[i]))<2: continue
        a.append(roc_auc_score(y[i],p[i]))
    return roc_auc_score(y,p),float(np.percentile(a,2.5)),float(np.percentile(a,97.5))

ths=np.linspace(0.05,0.6,23); out={"models":{},"thresholds":list(np.round(ths,3))}
rows=[]
for name,df in preds.items():
    y=df["y"].values.astype(int); p=df["p"].values.astype(float)
    auc,lo,hi=auc_ci(y,p)
    fpr,tpr,_=roc_curve(y,p)
    # 10-bin calibration
    bins=np.quantile(p,np.linspace(0,1,11)); bins[0]-=1e-6
    idx=np.digitize(p,bins[1:-1]); cb=[]
    for b in range(10):
        m=idx==b
        if m.sum()>0: cb.append((float(p[m].mean()),float(y[m].mean()),int(m.sum())))
    sl,ic=cal_slope_intercept(y,p)
    # Youden operating point
    j=tpr-fpr; jt=_  # placeholder
    fpr2,tpr2,thr=roc_curve(y,p); k=np.argmax(tpr2-fpr2); thr_y=thr[k]
    yp=(p>=thr_y).astype(int)
    tn=np.sum((yp==0)&(y==0)); tp=np.sum((yp==1)&(y==1)); fp=np.sum((yp==1)&(y==0)); fn=np.sum((yp==0)&(y==1))
    sens=tp/(tp+fn); spec=tn/(tn+fp); ppv=tp/(tp+fp) if tp+fp else float("nan"); npv=tn/(tn+fn) if tn+fn else float("nan")
    nb=[net_benefit(y,p,t) for t in ths]
    out["models"][name]={"n":int(len(y)),"prevalence":round(float(y.mean()),3),
        "auc":round(auc,3),"lo":round(lo,3),"hi":round(hi,3),
        "pr_auc":round(float(average_precision_score(y,p)),3),"brier":round(float(brier_score_loss(y,p)),3),
        "cal_slope":round(sl,2),"cal_intercept":round(ic,2),
        "youden_thr":round(float(thr_y),3),"sens":round(float(sens),3),"spec":round(float(spec),3),
        "ppv":round(float(ppv),3),"npv":round(float(npv),3),
        "roc":{"fpr":list(np.round(fpr,4)),"tpr":list(np.round(tpr,4))},
        "calibration":cb,"net_benefit":[round(float(v),4) for v in nb]}
    rows.append(dict(model=name,n=len(y),auc=out["models"][name]["auc"],
        auc_ci=f"{lo:.3f}-{hi:.3f}",pr_auc=out["models"][name]["pr_auc"],brier=out["models"][name]["brier"],
        cal_slope=out["models"][name]["cal_slope"],sens=out["models"][name]["sens"],spec=out["models"][name]["spec"]))
# treat-all / treat-none net benefit for DCA reference (use GBM cohort prevalence)
yall=gbm["y"].values; prev=yall.mean()
out["treat_all_net_benefit"]=[round(float(prev-(1-prev)*(t/(1-t))),4) for t in ths]
# fold in fluctuation predictability + DL/LLM same-sample comparisons
out["fluctuation"]=json.load(open(C.INT/"dl.json"))["taskB_fluctuation_predictability"]
try: out["llm_same_sample"]=json.load(open(C.INT/"llm.json"))
except Exception: pass
json.dump(out,open(C.INT/"model_eval.json","w"),indent=2)
pd.DataFrame(rows).to_csv(C.TAB/"table_models.csv",index=False)
print(pd.DataFrame(rows).to_string(index=False))
