"""Production figures (NEJM-style muted palette) for the command-following study.
Fig 1 study flow; Fig 2 competing-risks CIF (overall + by phenotype); Fig 3 determinants forest
(Fine-Gray subdistribution HR + negative-binomial IRR); Fig 4 sedation depth.
eFigure 1 (instability: persistence curve + population heatmap) is built here; the model figure
(eFigure 2) is built by 31_figures_models.py.
"""
import sys; sys.path.insert(0,"code")
import numpy as np, pandas as pd, json, config as C
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from lib_cif import aalen_johansen, cif_bootstrap

# ---- journal style ----
plt.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Helvetica","Helvetica Neue","Arial","DejaVu Sans"],
    "font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#8794A0","axes.linewidth":0.8,"text.color":"#1F2A33","axes.labelcolor":"#1F2A33",
    "xtick.color":"#43525E","ytick.color":"#43525E","pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":600})
# NEJM-style muted grayish-blue palette: slate blues + grays, one desaturated brick accent
INK="#1F2A33"; SLATE="#3C5A73"; STEEL="#6E8DA3"; PALE="#A7BBC8"; MUTED="#697885"
BRICK="#9C4A45"; GOLD="#B79B6E"; GREY="#AEB6BC"; LGREY="#DDE2E6"; LABEL=INK
# semantic aliases kept for back-compatibility with the figure code below
BLUE=SLATE; GREEN=SLATE; SALMON=GOLD; ORANGE=BRICK
# ordered 6-step muted slate ramp for the phenotypes (dark -> light)
# muted, distinguishable cool tones (slate/steel/teal/indigo/gray) for the 6 phenotypes
RAMP=["#1F3A4D","#41707F","#7C99A8","#4C6480","#9AA7AE","#2F6F6B"]
OKABE=RAMP
def panel(ax,l,x=-0.16,y=1.04): ax.text(x,y,l,transform=ax.transAxes,fontsize=13,fontweight="bold",color=LABEL)
def save(fig,p):
    for e in ("pdf","png"): fig.savefig(f"{p}.{e}",dpi=600,bbox_inches="tight",pad_inches=0.15)
    plt.close(fig)

traj=pd.read_parquet(C.INT/"traj.parquet"); nf=traj[traj.base_follow==0].copy()
ml=pd.read_parquet(C.INT/"motor_long.parquet")
aim2=json.load(open(C.INT/"aim2.json")); aim3=json.load(open(C.INT/"aim3.json"))
adv=json.load(open(C.INT/"adv_stats.json")); a1=json.load(open(C.INT/"aim1.json"))
rev=json.load(open(C.INT/"revision_digest.json"))
sd=json.load(open(C.INT/"sed_table.json")); ts3=json.load(open(C.INT/"threestate_digest.json"))
PH=["AIS","TBI","ICH","SAH","SDH","anoxic"]
PHN={"AIS":"Ischemic stroke","TBI":"Traumatic","ICH":"ICH","SAH":"SAH","SDH":"Subdural","anoxic":"Anoxic"}
def build(s):
    t=np.clip(np.where(s.ever_obey==1,s.first_obey_hr,s.los_icu_h).astype(float),0.1,336);
    e=np.where(s.ever_obey==1,1,np.where(s.death_or_hospice==1,2,0)).astype(int); return t,e
def build3(s):  # 3-state: 1 recovery, 2 death/hospice, 3 alive-discharge-without-recovery
    t=np.clip(np.where(s.ever_obey==1,s.first_obey_hr,s.los_icu_h).astype(float),0.1,336)
    e=np.where(s.ever_obey==1,1,np.where(s.death_or_hospice==1,2,3)).astype(int); return t,e
G=np.arange(0,14*24+1,4.0); Gd=G/24

# ============ FIGURE 1: study flow ============
fig,ax=plt.subplots(figsize=(7.4,3.4)); ax.axis("off"); ax.set_xlim(0,1); ax.set_ylim(0,1)
def box(x,y,w,h,txt,fc="#EAF1F8",ec=BLUE):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.006,rounding_size=0.02",
        fc=fc,ec=ec,lw=1.0)); ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=8.7,color=LABEL)
nbi=14272; elig=len(traj); n=len(nf)
ever=int((nf.ever_obey==1).sum()); never=n-ever
dead=int(((nf.ever_obey==0)&(nf.death_or_hospice==1)).sum()); disc=never-dead
box(0.01,0.74,0.40,0.20,f"Acute brain-injury first ICU stays\nn = {nbi:,}",fc="#EBF0F4",ec=SLATE)
box(0.01,0.41,0.40,0.20,f"Eligible: ≥3 motor exams\nn = {elig:,}",fc="#EBF0F4",ec=SLATE)
box(0.01,0.08,0.40,0.22,f"Not following commands at admission\n(baseline non-followers)\nn = {n:,}",fc="#E3E8EC",ec=MUTED)
box(0.56,0.70,0.42,0.17,f"Recovered command-following\nn = {ever:,}  ({100*ever/n:.0f}%)",fc="#E2EAF0",ec=SLATE)
box(0.56,0.40,0.42,0.17,f"Died / hospice without recovery\nn = {dead:,}  ({100*dead/n:.0f}%)",fc="#F1E7E6",ec=BRICK)
box(0.56,0.10,0.42,0.17,f"Discharged alive, never followed\nn = {disc:,}  ({100*disc/n:.0f}%)",fc="#F0EEE9",ec=GOLD)
for y0,y1 in [(0.74,0.61),(0.41,0.30)]: ax.annotate("",xy=(0.21,y1),xytext=(0.21,y0),arrowprops=dict(arrowstyle="-|>",color=MUTED,lw=1.1))
for yt in (0.785,0.485,0.185): ax.annotate("",xy=(0.56,yt),xytext=(0.41,0.19),arrowprops=dict(arrowstyle="-|>",color=MUTED,lw=1.0))
save(fig,str(C.FIG/"fig1_flow"))

# ============ FIGURE 2: competing-risks CIF ============
fig=plt.figure(figsize=(10.2,4.0)); gs=fig.add_gridspec(1,2,width_ratios=[1,1.08],wspace=0.30)
# (a) stacked overall + risk table
t,e=build(nf); r=aalen_johansen(t,e,[1,2],G)
t3,e3=build3(nf); r3=aalen_johansen(t3,e3,[1,2,3],G); obey,death,disc=r3[1],r3[2],r3[3]
lo,hi=cif_bootstrap(t,e,[1,2],G,1,B=300)
axA=fig.add_subplot(gs[0,0])
axA.fill_between(Gd,0,obey,color=GREEN,alpha=.85,label="Command-following (ever)",lw=0)
axA.fill_between(Gd,obey,obey+death,color=ORANGE,alpha=.8,label="Death / hospice",lw=0)
axA.fill_between(Gd,obey+death,obey+death+disc,color=SALMON,alpha=.85,label="Discharged, never followed",lw=0)
axA.fill_between(Gd,obey+death+disc,1,color=GREY,alpha=.5,label="Still in ICU, not following",lw=0)
# overlay: SUSTAINED command-following (terminal maintained run); the gap to the band top is relapse
mlrF=pd.read_parquet(C.INT/"motor_long_rev.parquet"); byo={s:g.sort_values("hr") for s,g in mlrF.groupby("stay_id")}
def _sus(sid):
    g=byo.get(sid)
    if g is None: return np.nan
    ob2=g["obeys"].values; hr=g["hr"].values
    if ob2.sum()==0 or ob2[-1]==0: return np.nan
    i=len(ob2)-1
    while i>0 and ob2[i-1]==1: i-=1
    return float(hr[i])
sh=np.array([_sus(s) for s in nf.stay_id])
ts=np.clip(np.where(~np.isnan(sh),sh,nf.los_icu_h.values),0.1,336)
es=np.where(~np.isnan(sh),1,np.where(nf.death_or_hospice.values==1,2,3)).astype(int)
suscif=aalen_johansen(ts,es,[1,2,3],G)[1]
axA.plot(Gd,suscif,color="white",lw=2.1); axA.plot(Gd,suscif,color="#11202B",lw=1.3,ls=(0,(5,2)),label="Command-following (sustained)")
axA.annotate("relapse",xy=(11,(obey[np.argmin(np.abs(Gd-11))]+suscif[np.argmin(np.abs(Gd-11))])/2),
             xytext=(7.4,0.40),fontsize=7.6,color="white",ha="center",
             arrowprops=dict(arrowstyle="->",color="white",lw=0.8))
axA.set_xlim(0,14); axA.set_ylim(0,1); axA.set_xlabel("Days since ICU admission"); axA.set_ylabel("Cumulative incidence")
axA.legend(loc="lower right",frameon=False,fontsize=8.0,labelcolor=INK); panel(axA,"a",x=-0.17)
# risk table under axis
for d,lab in [(1,"24h"),(3,"3d"),(7,"7d"),(14,"14d")]:
    ob=obey[np.argmin(np.abs(Gd-d))]
    axA.text(d,-0.17,f"{ob*100:.0f}",ha="center",va="top",fontsize=7.6,color=GREEN,transform=axA.transData)
axA.text(0,-0.17,"CF %:",ha="right",va="top",fontsize=7.6,color=MUTED)
# (b) phenotype CIF
axB=fig.add_subplot(gs[0,1])
ends=[]
for i,p in enumerate(PH):
    ti,ei=build3(nf[nf.phenotype==p]); cf=aalen_johansen(ti,ei,[1,2,3],G)[1]
    axB.plot(Gd,cf,color=OKABE[i],lw=2.0); ends.append((cf[-1],OKABE[i],PHN[p]))
# direct end-of-line labels (NEJM/Lancet style), nudged apart so close curves stay legible
ends.sort(key=lambda z:z[0]); ys=[e[0] for e in ends]
adj=list(ys)
for k in range(1,len(adj)):
    if adj[k]-adj[k-1]<0.035: adj[k]=adj[k-1]+0.035
for (yv,col,name),ya in zip(ends,adj):
    axB.plot([14.05,14.5],[yv,ya],color=col,lw=0.6,clip_on=False)
    axB.text(14.6,ya,name,color=col,fontsize=8.0,va="center",fontweight="bold",clip_on=False)
axB.set_xlim(0,14); axB.set_ylim(0,0.85); axB.set_xlabel("Days since ICU admission")
axB.set_ylabel("Cumulative incidence of command-following")
gp=adv["gray_global"]["p"]
axB.text(0.03,0.93,f"Gray test across phenotypes: P {'< .001' if gp<0.001 else '= %.3f'%gp}",
         transform=axB.transAxes,fontsize=8.2,color=LABEL)
panel(axB,"b",x=-0.16)
save(fig,str(C.FIG/"fig2_cif"))

# ============ eFIGURE 1: instability of recovery (persistence curve + population heatmap) ============
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap as _LC
mlr=pd.read_parquet(C.INT/"motor_long_rev.parquet")
rc=traj[(traj.base_follow==0)&(traj.ever_obey==1)].copy()
pj=json.load(open(C.INT/"persistence.json"))
figE=plt.figure(figsize=(11.0,4.4)); gsE=figE.add_gridspec(1,2,width_ratios=[1.0,1.18],wspace=0.30)
# (a) persistence curve: % of post-recovery examinations still showing command-following
axA=figE.add_subplot(gsE[0])
xd=np.array(pj["centers_days"]); pct=np.array(pj["pct"]); lo=np.array(pj["lo"]); hi=np.array(pj["hi"])
axA.axhline(100,color=MUTED,lw=0.9,ls=(0,(4,3)))
axA.text(6.25,100,"if recovery\nwere stable",fontsize=7.2,color=MUTED,va="center")
axA.fill_between(xd,lo,hi,color=SLATE,alpha=0.16,lw=0)
axA.plot(xd,pct,color=SLATE,lw=2.1,marker="o",ms=4.5,mec="white",mew=0.6)
axA.annotate(f"{pj['next_exam_confirm']:.0f}% still following\nat the next examination",xy=(xd[0],pct[0]),
             xytext=(0.55,63),fontsize=7.9,color=INK,arrowprops=dict(arrowstyle="->",color=MUTED,lw=0.8))
axA.text(xd[-1],pct[-1]-5.5,f"~{pct[-1]:.0f}%",fontsize=8.2,color=SLATE,ha="center",fontweight="bold")
axA.set_ylim(50,104); axA.set_xlim(0,6.6); axA.set_xticks([0,1,2,3,4,5,6])
axA.set_xlabel("Days since first command-following")
axA.set_ylabel("Examinations showing command-following, %"); panel(axA,"a",x=-0.18)
# (b) full-population heatmap
rcs=rc.sort_values("first_obey_hr"); by={s:g.sort_values("hr") for s,g in mlr[mlr.stay_id.isin(rcs.stay_id)].groupby("stay_id")}
bins=np.arange(0,14*24+1,4.0); ctr=(bins[:-1]+bins[1:])/2
M=np.full((len(rcs),len(ctr)),np.nan)
for rr,sid in enumerate(rcs.stay_id):
    g=by.get(sid)
    if g is None: continue
    hrs=g["hr"].values; ob=g["obeys"].values; last=hrs.max(); k=np.searchsorted(hrs,ctr,side="right")-1
    for j,c in enumerate(ctr):
        if c>last+2: continue
        M[rr,j]=0.0 if k[j]<0 else float(ob[k[j]])
axB=figE.add_subplot(gsE[1]); cmL=_LC(["#CBD3DA",SLATE]); cmL.set_bad("white")
axB.imshow(np.ma.masked_invalid(M),aspect="auto",cmap=cmL,vmin=0,vmax=1,extent=[0,14,len(rcs),0],interpolation="nearest")
axB.set_xlabel("Days since ICU admission"); axB.set_xticks([0,2,4,6,8,10,12,14])
axB.set_ylabel(f"All {len(rcs):,} recoverers (one per row,\nsorted by time to first command-following)",fontsize=8.4)
axB.set_yticks([])
axB.legend(handles=[Patch(fc=SLATE,label="Following commands"),Patch(fc="#CBD3DA",label="Not following"),
                    Patch(fc="white",ec="#BFC7CE",label="After discharge or death")],
           loc="lower right",frameon=True,framealpha=0.92,fontsize=8.0,edgecolor="#E2E8F0")
panel(axB,"b",x=-0.07)
for e in ("pdf","png"): figE.savefig(str(C.FIG/f"efig_trajectories.{e}"),dpi=600,bbox_inches="tight",pad_inches=0.15)
plt.close(figE)

# ============ FIGURE 4: determinants forest ============
fig,(axA,axB)=plt.subplots(1,2,figsize=(9.6,4.0));
LBL={"ph_TBI":"Traumatic (vs IS)","ph_ICH":"ICH (vs IS)","ph_SAH":"SAH (vs IS)","ph_SDH":"Subdural (vs IS)",
     "ph_anoxic":"Anoxic (vs IS)","age10":"Age, per 10 y","female":"Female","base_sed":"Sedated at baseline",
     "vent":"Mechanically ventilated"}
def forest(ax,d,key,title,xlim,color,ticks=None):
    terms=[t for t in LBL if t in d]; ys=np.arange(len(terms))[::-1]
    for t,y in zip(terms,ys):
        v=d[t]; est,lo,hi=v[key],v["lo"],v["hi"]
        sig = v["p"]<0.05
        c = color if sig else GREY
        ax.plot([lo,hi],[y,y],color=c,lw=2.0); ax.scatter([est],[y],color=c,s=42,zorder=3,edgecolor="white",lw=0.8)
        ax.text(xlim[1]*0.99,y,f"{est:.2f}",va="center",ha="right",fontsize=7.8,color=LABEL)
    ax.axvline(1,color="#9CA3AF",lw=0.8,ls="--"); ax.set_yticks(ys); ax.set_yticklabels([LBL[t] for t in terms],fontsize=8.4)
    ax.set_xscale("log"); ax.set_xlim(*xlim); ax.set_xlabel(title); ax.set_ylim(-0.5,len(terms)-0.5)
    import matplotlib.ticker as mt
    ax.xaxis.set_major_locator(mt.FixedLocator(ticks)); ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.xaxis.set_major_formatter(mt.FixedFormatter([str(x) for x in ticks]))
forest(axA,adv["fine_gray_subdistribution"],"SHR","Subdistribution HR for command-following",(0.28,2.1),BLUE,
       ticks=[0.3,0.5,1.0,2.0])
panel(axA,"a",x=-0.42)
# negative-binomial IRR for crossings, PER EXAMINATION (offset for exam count)
nb=rev["negbin_crossings_exam_offset"]
forest(axB,nb,"IRR","Per-examination IRR for threshold crossings",(0.5,1.6),SLATE,
       ticks=[0.5,0.7,1.0,1.5])
panel(axB,"b",x=-0.30)
fig.tight_layout(); save(fig,str(C.FIG/"fig4_determinants"))

# ============ FIGURE 5: sedation depth (revised) ============
fig=plt.figure(figsize=(11.6,3.7)); gs=fig.add_gridspec(1,3,width_ratios=[1,1.05,1],wspace=0.5)
# (a) RASS dose-response: non-following % by RASS level
axA=fig.add_subplot(gs[0,0]); dr=sd["rass_doseresponse"]
levs=sorted((int(k) for k in dr),key=int); ys=[100*dr[str(l)] for l in levs]
cols=[ORANGE if l<=-4 else BLUE for l in levs]
axA.bar(levs,ys,color=cols,width=.8,edgecolor="white")
axA.axvspan(-5.5,-3.5,color=ORANGE,alpha=.08)
axA.set_xlabel("Richmond Agitation-Sedation Scale"); axA.set_ylabel("Non-following examinations, %")
axA.set_ylim(0,100); axA.set_xticks(levs); panel(axA,"a",x=-0.20)
axA.text(-4.5,90,"deep\nsedation",ha="center",fontsize=7.6,color=ORANGE)
# (b) forest of sedation contrasts (RR)
axB=fig.add_subplot(gs[0,1])
contr=[("Deep sedation\n(RASS -4/-5)","deep_vs_light"),("Active hypnotic","hypnotic_vs_none"),
       ("Active opioid","opioid_vs_none"),("Invasive ventilation","vent_vs_none"),
       ("≤6 h after\nhypnotic stop","recent_stop_vs_longoff")]
yy=np.arange(len(contr))[::-1]
for (lab,key),y in zip(contr,yy):
    v=sd[key]; axB.plot([v["lo"],v["hi"]],[y,y],color=PALE,lw=2.4)
    axB.scatter([v["RR"]],[y],color=SLATE,s=48,zorder=3,edgecolor="white",lw=0.8)
    axB.text(v["hi"]+0.06,y,f"{v['RR']:.2f}",va="center",fontsize=8.0,color=LABEL)
axB.axvline(1,color="#9CA3AF",lw=0.8,ls="--"); axB.set_yticks(yy); axB.set_yticklabels([l for l,_ in contr],fontsize=8.2)
axB.set_xlim(0.9,4.2); axB.set_xlabel("Relative risk of a non-following examination"); panel(axB,"b",x=-0.42)
# (c) depth-stratified CIF
axC=fig.add_subplot(gs[0,2])
ns=nf[nf.sed_frac==0]; tn,en=build3(ns); rn=aalen_johansen(tn,en,[1,2,3],G)[1]
deep_stays=set(pd.read_parquet(C.INT/"motor_long_rev.parquet").query("rass<=-4").stay_id)
nd=nf[~nf.stay_id.isin(deep_stays)]; td,ed=build3(nd); rd=aalen_johansen(td,ed,[1,2,3],G)[1]
tall,eall=build3(nf); rec_all=aalen_johansen(tall,eall,[1,2,3],G)[1]
axC.plot(Gd,rec_all,color=SLATE,lw=2.0,label=f"All (n={len(nf):,})")
axC.plot(Gd,rd,color=BRICK,lw=2.0,ls="-",label=f"Never deeply sedated (n={len(nd):,})")
axC.plot(Gd,rn,color=STEEL,lw=2.0,ls=(0,(4,2)),label=f"Never sedated (n={len(ns):,})")
axC.set_xlim(0,14); axC.set_ylim(0,0.85); axC.set_xlabel("Days since ICU admission")
axC.set_ylabel("CIF of command-following"); axC.legend(loc="lower right",frameon=False,fontsize=7.8); panel(axC,"c",x=-0.20)
fig.tight_layout(); save(fig,str(C.FIG/"fig5_sedation"))
print("figures 1-5 written:",sorted(p.name for p in C.FIG.glob("fig[1-5]*.pdf")))
