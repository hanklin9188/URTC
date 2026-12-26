"""Regenerate README figures from the included evidence, without a GPU."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parents[1]
out = root / "figures"
out.mkdir(exist_ok=True)
ink, teal, blue, orange = "#162d49", "#00796e", "#375dba", "#ba5520"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink,
                     "ytick.color": ink, "font.size": 12, "svg.hashsalt": "paper"})

def rows(name):
    with (root / "evidence" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))

def architecture(stages):
    fig, ax = plt.subplots(figsize=(13, 2.05))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 13), ylim=(0, 2.05))
    ax.axis("off")
    for i, (title, a, b) in enumerate(stages):
        x = .12 + i * 3.29
        color = [blue, teal, teal, orange][i]
        ax.add_patch(FancyBboxPatch((x,.13), 2.86, 1.78, boxstyle="round,pad=0.02,rounding_size=.12",
                                    fc=color+"0D", ec=color+"70"))
        for y, label, size, c in [(1.60, f"0{i+1}",10,color),(1.21,title,14,ink),(.75,a,12,ink),(.40,b,12,ink)]:
            ax.text(x+.16,y,label,fontsize=size,color=c,weight="bold" if y>1 else "normal",va="center")
        if i < 3:
            ax.annotate("", (x+3.28,1), (x+2.87,1), arrowprops=dict(arrowstyle="->",color=ink,lw=1.6))
    fig.savefig(out/"architecture.svg",metadata={"Date":None})
    plt.close(fig)

def panel(ax, title, axis="y"):
    ax.set_title(title, loc="left", pad=16, weight="bold", fontsize=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis=axis,color="#dfe6ef")
    ax.set_axisbelow(True)

def save(fig):
    fig.savefig(out/"results.png", dpi=180, bbox_inches="tight", pad_inches=.3)

architecture([("Profile", "BF16 reference", "Prefill + decode"),
              ("Build policies", "KV, MLP, attention", "and output head"),
              ("Validate", "PPL, KL, retrieval", "Per-batch selection"),
              ("Frozen test", "CUDA Graph replay", "End-to-end timing")])
data = {(r["id"], int(r["batch"])): r for r in rows("flagship")}
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.1),gridspec_kw={"wspace":.38})
panel(a,"A    End-to-end throughput")
panel(b,"B    Output distortion at batch 1","x")
systems=[("bf16","BF16 Graph",ink),("qc7","QC7",blue),("winner","URTC",teal),("vllm-wkv","vLLM W+KV FP8",orange)]
for i,(k,name,c) in enumerate(systems):
    x=[1,4,8]
    a.plot(x,[float(data[k,j]["tps"]) for j in x],marker="o",lw=3 if k=="winner" else 2,
           label=name,color=c)
    val=float(data[k,1]["kl"])*1000
    b.barh(3-i,val,color=c,height=.48)
    b.text(val+.22,3-i,f"{val:.2f}",va="center",color=c,weight="bold")
a.set(xticks=x,xlabel="Batch size",ylabel="Output tokens / s",ylim=(40,233))
a.legend(frameon=False,fontsize=10,loc="upper left")
b.set(yticks=range(4),yticklabels=[s[1] for s in systems[::-1]],xlim=(0,14.5),xlabel="KL × 1,000   /   lower is better")
save(fig)
