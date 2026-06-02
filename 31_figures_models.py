"""Figure 6: AI model performance and fluctuation predictability.
(a) ROC curves; (b) calibration; (c) decision-curve net benefit; (d) next-exam fluctuation predictability.
"""
import sys; sys.path.insert(0,"code")
import numpy as np, json, config as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Helvetica","Arial","DejaVu Sans"],
    "font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8794A0",
    "axes.linewidth":0.8,"text.color":"#1F2A33","axes.labelcolor":"#1F2A33","xtick.color":"#43525E",
    "ytick.color":"#43525E","pdf.fonttype":42,"ps.fonttype":42})
LABEL,MUTED="#1F2A33","#697885"
# NEJM-style muted slate/gray + one brick accent
COLS={"Gradient boosting":"#3C5A73","Deep temporal (GRU)":"#6E8DA3","Local LLM (Qwen3.5-4B)":"#9C4A45"}
def panel(ax,l,x=-0.2): ax.text(x,1.04,l,transform=ax.transAxes,fontsize=13,fontweight="bold",color=LABEL)
ev=json.load(open(C.INT/"model_eval.json")); M=ev["models"]; ths=np.array(ev["thresholds"])

fig=plt.figure(figsize=(11.4,3.7)); gs=fig.add_gridspec(1,4,wspace=0.42)
# (a) ROC
axA=fig.add_subplot(gs[0,0])
for name,m in M.items():
    axA.plot(m["roc"]["fpr"],m["roc"]["tpr"],color=COLS.get(name,"#666"),lw=1.8,
             label=f"{name.split(' (')[0]} {m['auc']:.2f}")
axA.plot([0,1],[0,1],color="#9CA3AF",lw=0.8,ls="--")
axA.set_xlabel("1 - specificity"); axA.set_ylabel("Sensitivity"); axA.set_xlim(0,1); axA.set_ylim(0,1)
axA.legend(loc="lower right",frameon=False,fontsize=8.8,title="AUROC",title_fontsize=9.0); panel(axA,"a")
# (b) calibration
axB=fig.add_subplot(gs[0,1])
axB.plot([0,1],[0,1],color="#9CA3AF",lw=0.8,ls="--")
for name,m in M.items():
    cb=np.array(m["calibration"]); axB.plot(cb[:,0],cb[:,1],marker="o",ms=3.4,lw=1.3,color=COLS.get(name,"#666"))
axB.set_xlabel("Predicted probability"); axB.set_ylabel("Observed frequency"); axB.set_xlim(0,1); axB.set_ylim(0,1); panel(axB,"b")
# (c) decision curve
axC=fig.add_subplot(gs[0,2])
axC.plot(ths,ev["treat_all_net_benefit"],color="#9CA3AF",lw=1.0,ls="--",label="Treat all")
axC.axhline(0,color="#C0C4CC",lw=0.8)
for name,m in M.items():
    axC.plot(ths,m["net_benefit"],color=COLS.get(name,"#666"),lw=1.6,label=name.split(" (")[0])
axC.set_xlabel("Threshold probability"); axC.set_ylabel("Net benefit"); axC.set_xlim(ths.min(),ths.max())
axC.set_ylim(-0.05,max(m["net_benefit"][0] for m in M.values())*1.15); axC.legend(loc="upper right",frameon=False,fontsize=8.2); panel(axC,"c")
# (d) fluctuation predictability
axD=fig.add_subplot(gs[0,3]); fl=ev["fluctuation"]
bars=["Markov-1","GRU"]; vals=[fl["markov_auc"],fl["gru_auc"]]
axD.bar([0,1],vals,color=["#AEB6BC","#3C5A73"],width=.6,edgecolor="white")
axD.set_ylim(0.85,1.0); axD.set_xticks([0,1]); axD.set_xticklabels(bars,fontsize=9)
for i,v in enumerate(vals): axD.text(i,v+0.002,f"{v:.3f}",ha="center",fontsize=8.2)
axD.set_ylabel("Next-exam AUROC");
axD.text(0.5,0.872,f"P(next obeys | obeys) = {fl['p_next_obeys_given_obeys']:.2f}\nP(next obeys | not) = {fl['p_next_obeys_given_not']:.2f}",
         transform=axD.transAxes if False else axD.get_xaxis_transform(),ha="center",fontsize=7.0,color=MUTED)
panel(axD,"d",x=-0.28)
fig.tight_layout();
for e in ("pdf","png"): fig.savefig(str(C.FIG/f"fig6_models.{e}"),dpi=600,bbox_inches="tight",pad_inches=0.15)
plt.close(fig); print("fig6_models written")
