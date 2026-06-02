"""Deep temporal models on the serial bedside-exam sequence (PyTorch, Apple MPS).
Task A  - predict SUSTAINED command-following from the first-24h exam sequence (GRU), 5-fold OOF,
          compared head-to-head with the gradient-boosted tabular model (Aim 4).
Task B  - FLUCTUATION PREDICTABILITY: predict the next examination's command-following state from the
          sequence so far (GRU sequence labeling) vs a first-order Markov baseline. Quantifies how much
          of the bedside flicker is structured rather than stochastic.
Outputs intermediate/dl.json, intermediate/oof_dl.parquet.
"""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, config as C
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print("device:", DEV)

co = pd.read_parquet(C.INT/"cohort.parquet")[["stay_id"]]
ml = pd.read_parquet(C.INT/"motor_long.parquet").sort_values(["stay_id","hr"])
traj = pd.read_parquet(C.INT/"traj.parquet")
nf = traj[traj.base_follow==0].copy()

# ---- per-exam feature builder ----
def seq_features(g):
    g = g.sort_values("hr")
    hr = g["hr"].values.astype(float)
    dt = np.diff(hr, prepend=hr[0])
    return np.stack([g["score"].values/6.0, g["obeys"].values.astype(float),
                     g["sed"].values.astype(float), g["nmb"].values.astype(float),
                     np.clip(hr,0,336)/336.0, np.clip(dt,0,48)/48.0], axis=1).astype(np.float32)

def pad(seqs, maxlen):
    X = np.zeros((len(seqs), maxlen, seqs[0].shape[1]), np.float32)
    L = np.zeros(len(seqs), np.int64)
    for i,s in enumerate(seqs):
        s = s[:maxlen]; X[i,:len(s)] = s; L[i] = len(s)
    return X, L

class GRUClf(nn.Module):
    def __init__(self, d=6, h=48):
        super().__init__()
        self.gru = nn.GRU(d, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h,32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32,1))
    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hn = self.gru(packed)
        return self.head(hn[-1]).squeeze(-1)

def train_eval(Xtr,Ltr,ytr,Xte,Lte, epochs=40, lr=3e-3):
    m = GRUClf().to(DEV); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xtr_t=torch.tensor(Xtr).to(DEV); Ltr_t=torch.tensor(Ltr); ytr_t=torch.tensor(ytr.astype(np.float32)).to(DEV)
    for ep in range(epochs):
        m.train(); perm=torch.randperm(len(Xtr))
        for i in range(0,len(perm),256):
            idx=perm[i:i+256]
            opt.zero_grad(); out=m(Xtr_t[idx], Ltr_t[idx]); loss=lossf(out, ytr_t[idx]); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        p=torch.sigmoid(m(torch.tensor(Xte).to(DEV), torch.tensor(Lte))).cpu().numpy()
    return p

# ================= Task A: sustained recovery (first 24h), 5-fold OOF =================
m24 = ml[(ml.hr>=-2)&(ml.hr<=24)]
sub = nf[(nf.los_icu_h>=24)].copy()
seqs=[]; ids=[]; y=[]
by={s:g for s,g in m24.groupby("stay_id")}
for r in sub.itertuples():
    g=by.get(r.stay_id)
    if g is None or len(g)<1: continue
    seqs.append(seq_features(g)); ids.append(r.stay_id); y.append(int(r.sustained))
y=np.array(y); maxlen=min(16, max(len(s) for s in seqs))
X,L=pad(seqs, maxlen)
oof=np.zeros(len(y))
skf=StratifiedKFold(5, shuffle=True, random_state=0)
for tr,te in skf.split(X,y):
    oof[te]=train_eval(X[tr],L[tr],y[tr],X[te],L[te])
def auc_ci(yv,p,B=1000,seed=0):
    rng=np.random.default_rng(seed); n=len(yv); a=[]
    for _ in range(B):
        i=rng.integers(0,n,n)
        if len(np.unique(yv[i]))<2: continue
        a.append(roc_auc_score(yv[i],p[i]))
    return roc_auc_score(yv,p), float(np.percentile(a,2.5)), float(np.percentile(a,97.5))
auc,lo,hi=auc_ci(y,oof)
# paired bootstrap vs the GBM OOF (Aim 4)
gbm=pd.read_parquet(C.INT/"oof_preds.parquet").set_index("stay_id")
common=[i for i in ids if i in gbm.index]
ci_idx=[ids.index(i) for i in common]
yc=y[ci_idx]; pdl=oof[ci_idx]; pgb=gbm.loc[common,"p_model"].values
rng=np.random.default_rng(1); d=[]
for _ in range(1000):
    i=rng.integers(0,len(yc),len(yc))
    if len(np.unique(yc[i]))<2: continue
    d.append(roc_auc_score(yc[i],pdl[i])-roc_auc_score(yc[i],pgb[i]))
taskA={"n":int(len(y)),"auc":round(auc,3),"lo":round(lo,3),"hi":round(hi,3),
       "brier":round(float(brier_score_loss(y,oof)),3),
       "vs_gbm_delta_auc":{"mean":round(float(np.mean(d)),3),
         "lo":round(float(np.percentile(d,2.5)),3),"hi":round(float(np.percentile(d,97.5)),3),
         "p":round(float(2*min((np.array(d)<=0).mean(),(np.array(d)>=0).mean())),4)}}
pd.DataFrame({"stay_id":ids,"y":y,"p_dl":oof}).to_parquet(C.INT/"oof_dl.parquet",index=False)

# ================= Task B: next-state forecasting (fluctuation predictability) =================
rc = nf[nf.ever_obey==1]["stay_id"].values
seqs_b={s:seq_features(g) for s,g in ml[ml.stay_id.isin(rc)].groupby("stay_id") if len(g)>=4}
keys=list(seqs_b.keys()); rng=np.random.default_rng(0); rng.shuffle(keys)
cut=int(.8*len(keys)); tr_k,te_k=keys[:cut],keys[cut:]
class GRUSeq(nn.Module):
    def __init__(self,d=6,h=48):
        super().__init__(); self.gru=nn.GRU(d,h,batch_first=True); self.head=nn.Linear(h,1)
    def forward(self,x): o,_=self.gru(x); return self.head(o).squeeze(-1)
def batches(keys,bs=128):
    for i in range(0,len(keys),bs):
        ks=keys[i:i+bs]; ml_=max(len(seqs_b[k]) for k in ks)
        X=np.zeros((len(ks),ml_,6),np.float32); Y=np.full((len(ks),ml_),-1.0,np.float32); M=np.zeros((len(ks),ml_),np.float32)
        for j,k in enumerate(ks):
            s=seqs_b[k]; X[j,:len(s)]=s
            ob=s[:,1]  # obeys channel
            Y[j,:len(s)-1]=ob[1:]; M[j,:len(s)-1]=1.0   # predict next-step obeys
        yield torch.tensor(X),torch.tensor(Y),torch.tensor(M)
mB=GRUSeq().to(DEV); opt=torch.optim.Adam(mB.parameters(),lr=3e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss(reduction="none")
for ep in range(35):
    mB.train(); rng.shuffle(tr_k)
    for X,Y,M in batches(tr_k):
        X,Y,M=X.to(DEV),Y.to(DEV),M.to(DEV)
        opt.zero_grad(); out=mB(X); l=(lf(out,Y.clamp(min=0))*M).sum()/M.sum(); l.backward(); opt.step()
mB.eval(); P=[]; T=[]
with torch.no_grad():
    for X,Y,M in batches(te_k):
        out=torch.sigmoid(mB(X.to(DEV))).cpu().numpy(); m=M.numpy().astype(bool); y_=Y.numpy()
        P.append(out[m]); T.append(y_[m])
P=np.concatenate(P); T=np.concatenate(T)
# Markov-1 baseline: P(next obeys | current obeys) from training transitions
cur=[]; nxt=[]
for k in tr_k:
    ob=seqs_b[k][:,1]; cur.append(ob[:-1]); nxt.append(ob[1:])
cur=np.concatenate(cur); nxt=np.concatenate(nxt)
p11=nxt[cur==1].mean(); p01=nxt[cur==0].mean()
curte=[];
for k in te_k:
    curte.append(seqs_b[k][:,1][:-1])
curte=np.concatenate(curte)
mark=np.where(curte==1,p11,p01)
taskB={"n_transitions":int(len(T)),"gru_auc":round(float(roc_auc_score(T,P)),3),
       "markov_auc":round(float(roc_auc_score(T,mark)),3),
       "gru_brier":round(float(brier_score_loss(T,P)),3),
       "markov_brier":round(float(brier_score_loss(T,mark)),3),
       "p_next_obeys_given_obeys":round(float(p11),3),"p_next_obeys_given_not":round(float(p01),3)}

out={"device":str(DEV),"taskA_sustained_recovery":taskA,"taskB_fluctuation_predictability":taskB}
json.dump(out,open(C.INT/"dl.json","w"),indent=2)
print(json.dumps(out,indent=2))
