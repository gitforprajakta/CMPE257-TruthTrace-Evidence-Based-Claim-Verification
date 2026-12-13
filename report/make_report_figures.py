"""Build the three figures used in report/TruthTrace_Final_Report.tex.

Run from the repository root after the pipeline has written results/:
    python report/make_report_figures.py
"""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "texgyretermes" in f.lower(): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family":"serif","font.serif":["TeX Gyre Termes","Times New Roman","Liberation Serif","DejaVu Serif"],"font.size":9,"axes.titlesize":9.5,"pdf.fonttype":42})
R="results/metrics/"
t=json.load(open(R+"tfidf_lr_full.json")); s=json.load(open(R+"sbert_lr_full.json"))
lab=["Sup.","Ref.","NEE","Conf."]
fig,axes=plt.subplots(1,2,figsize=(3.5,1.95))
for ax,m,name in zip(axes,[t,s],["(a) TF-IDF + LR","(b) SBERT + LR"]):
    cm=np.array(m["confusion_matrix_normalized"]); raw=np.array(m["confusion_matrix"])
    ax.imshow(cm,cmap="Blues",vmin=0,vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j,i,f"{cm[i,j]:.2f}\n({raw[i,j]})",ha="center",va="center",fontsize=5.6,color="white" if cm[i,j]>0.55 else "black")
    ax.set_xticks(range(4),lab); ax.set_yticks(range(4),lab)
    ax.set_xlabel("Predicted",fontsize=7); ax.set_ylabel("True",fontsize=7); ax.set_title(name,fontsize=7.5); ax.tick_params(labelsize=6.5)
fig.tight_layout(); fig.savefig("report/fig/confusion.pdf",bbox_inches="tight")
# per-class F1 vs paper
paper=[.48,.74,.59,.15]
tf=[t["per_class"][k]["f1"] for k in t["labels"]]; sb=[s["per_class"][k]["f1"] for k in s["labels"]]
fig,ax=plt.subplots(figsize=(3.4,2.2)); x=np.arange(4); w=.27
ax.bar(x-w,tf,w,label="TF-IDF + LR (ours)",color="#1f6f8b")
ax.bar(x,sb,w,label="SBERT + LR (ours)",color="#e0a458")
ax.bar(x+w,paper,w,label="BERT-large, gold ev. [1]",color="#9a9a9a",hatch="//",edgecolor="white")
ax.set_xticks(x,lab); ax.set_ylabel("F1"); ax.set_ylim(0,0.9); ax.legend(fontsize=7,frameon=False,loc="upper right")
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("report/fig/perclass.pdf",bbox_inches="tight")
# ablation
import csv
rows=list(csv.DictReader(open("results/tables/ablation.csv")))
modes=["claim_only","evidence_only","full"]; ml=["Claim only","Evidence only","Claim + evidence"]
fig,ax=plt.subplots(figsize=(3.4,1.9)); x=np.arange(3)
for k,(mod,c,off) in enumerate([("tfidf_lr","#1f6f8b",-.18),("sbert_lr","#e0a458",.18)]):
    v=[float(next(r for r in rows if r["model"]==mod and r["input_mode"]==m)["macro_f1"]) for m in modes]
    b=ax.bar(x+off,v,.36,color=c,label="TF-IDF + LR" if k==0 else "SBERT + LR")
    for xi,vi in zip(x+off,v): ax.text(xi,vi+.01,f"{vi:.3f}",ha="center",fontsize=7)
ax.axhline(0.1926,ls="--",lw=.8,color="k"); ax.text(2.45,0.20,"majority",fontsize=7,ha="right")
ax.set_xticks(x,ml); ax.set_ylabel("Macro-F1"); ax.set_ylim(0,.58); ax.legend(fontsize=7,frameon=False,loc="upper left")
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("report/fig/ablation.pdf",bbox_inches="tight")
