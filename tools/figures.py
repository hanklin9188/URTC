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
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 12,
        "svg.hashsalt": "paper",
    }
)


def rows(name):
    with (root / "evidence" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def architecture(stages):
    fig, ax = plt.subplots(figsize=(13, 2.05))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 13), ylim=(0, 2.05))
    ax.axis("off")
    for i, (title, a, b) in enumerate(stages):
        x = 0.12 + i * 3.29
        color = [blue, teal, teal, orange][i]
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.13),
                2.86,
                1.78,
                boxstyle="round,pad=0.02,rounding_size=.12",
                fc=color + "0D",
                ec=color + "70",
            )
        )
        for y, label, size, c in [
            (1.60, f"0{i + 1}", 10, color),
            (1.21, title, 14, ink),
            (0.75, a, 12, ink),
            (0.40, b, 12, ink),
        ]:
            ax.text(
                x + 0.16,
                y,
                label,
                fontsize=size,
                color=c,
                weight="bold" if y > 1 else "normal",
                va="center",
            )
        if i < 3:
            ax.annotate(
                "",
                (x + 3.28, 1),
                (x + 2.87, 1),
                arrowprops=dict(arrowstyle="->", color=ink, lw=1.6),
            )
    fig.savefig(out / "architecture.svg", metadata={"Date": None})
    plt.close(fig)


def panel(ax, title, axis="y"):
    ax.set_title(title, loc="left", pad=16, weight="bold", fontsize=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis=axis, color="#dfe6ef")
    ax.set_axisbelow(True)


def save(fig):
    fig.savefig(out / "results.png", dpi=180, bbox_inches="tight", pad_inches=0.3)


architecture(
    [
        ("Profile", "BF16 reference", "Prefill + decode"),
        ("Build policies", "KV, MLP, attention", "and output head"),
        ("Validate", "PPL, KL, retrieval", "Per-batch selection"),
        ("Frozen test", "CUDA Graph replay", "End-to-end timing"),
    ]
)
data = {(r["id"], int(r["batch"])): r for r in rows("flagship")}
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.1), gridspec_kw={"wspace": 0.38})
panel(a, "A    End-to-end throughput")
panel(b, "B    P95 time to first token")
systems = [
    ("bf16", "BF16 Graph", ink),
    ("qc7", "QC7", blue),
    ("winner", "URTC", teal),
    ("vllm-wkv", "vLLM W+KV FP8", orange),
]
for i, (k, name, c) in enumerate(systems):
    x = [1, 4, 8]
    a.plot(
        x,
        [float(data[k, j]["tps"]) for j in x],
        marker="o",
        lw=3 if k == "winner" else 2,
        label=name,
        color=c,
    )
    b.plot(
        x,
        [float(data[k, j]["ttft95_ms"]) / 1000 for j in x],
        color=c,
        marker="osD^"[i],
        linestyle=["--", ":", "-", "-."][i],
        label=name,
        lw=2.3,
    )
a.set(xticks=x, xlabel="Batch size", ylabel="Output tokens / s", ylim=(40, 233))
a.legend(frameon=False, fontsize=10, loc="upper left")
b.set(xticks=x, xlabel="Batch size", ylabel="Seconds", ylim=(0, 5.3))
b.legend(frameon=False, fontsize=10, loc="upper left")
save(fig)


# Each panel uses a single workload and the same ordering for both metrics.
def export(fig, name):
    fig.savefig(out / (name + ".png"), dpi=180, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)


def comparison(name, labels, colors, left, right):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.5, 0.52 * len(labels) + 1.15),
        gridspec_kw={"wspace": 0.14},
        sharey=True,
    )
    for ax, (title, values, precision) in zip(axes, [left, right], strict=True):
        panel(ax, title, "x")
        ax.set_xlim(0, max(values) * 1.24)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.set_yticks(range(len(labels)), labels[::-1])
        ax.tick_params(labelsize=11)
        for i, (value, color) in enumerate(zip(values, colors, strict=True)):
            y = len(labels) - 1 - i
            ax.barh(y, value, color=color, height=0.49)
            ax.text(
                value + max(values) * 0.024,
                y,
                f"{value:.{precision}f}",
                va="center",
                color=color,
                fontsize=11,
                weight="bold" if color == teal else "normal",
            )
    export(fig, name)


# Batch 1. External quality is only available for single-request probes.
systems = [
    "bf16",
    "winner",
    "vllm",
    "vllm-kv",
    "vllm-w",
    "vllm-wkv",
    "sglang",
    "sglang-w",
    "trt",
]


def flagship_values(field, scale=1):
    return [scale * float(data[k, 1][field]) for k in systems]


comparison(
    "frameworks",
    [data[k, 1]["system"] for k in systems],
    [ink, teal, blue, blue, blue, orange, blue, blue, blue],
    ("A    Throughput  /  tokens per second", flagship_values("tps"), 2),
    ("B    KL vs. BF16  /  × 1,000", flagship_values("kl", 1000), 2),
)

perf = {
    (r["engine"], int(r["batch"])): r
    for r in rows("performance")
    if r["split"] == "test"
}
profiles = {
    (r["engine"], int(r["batch"])): r
    for r in rows("profiles")
    if r["matched"] == "True"
}
methods = ["bf16", "mi", "qc7", "qc7__mi", "split"]


def b8(field):
    return [float(perf[k, 8][field]) for k in methods]


comparison(
    "ablation",
    ["BF16 Graph", "MLP INT8", "QC7", "QC7 + MLP INT8", "URTC Split"],
    [ink, blue, blue, orange, teal],
    ("A    Decode  /  tokens per second", b8("decode"), 1),
    ("B    End to end  /  tokens per second", b8("tps"), 1),
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.24})
for ax, title, source, column, scale in [
    (axes[0], "A    Median GPU replay span  /  ms", profiles, "graph_median_ms", 1),
    (axes[1], "B    Peak GPU memory  /  GiB", perf, "device_peak_mib", 1 / 1024),
]:
    panel(ax, title)
    for method, label, c, marker in [
        ("bf16", "BF16 Graph", ink, "o"),
        ("qc7", "QC7", blue, "s"),
        ("winner", "URTC", teal, "D"),
    ]:
        x = [1, 4, 8]
        records = [source[data[method, b]["policy"], b] for b in x]
        if source is profiles:
            assert all(r["graph_launches"] == "127" for r in records)
        ax.plot(
            x,
            [float(r[column]) * scale for r in records],
            color=c,
            marker=marker,
            ls="--" if method == "bf16" else "-",
            markersize=9 if method == "bf16" else 6,
            markerfacecolor="white" if method == "bf16" else c,
            markeredgewidth=1.6,
            lw=2.3,
            label=label,
        )
    ax.set(xticks=x, xlabel="Batch size")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
export(fig, "gpu")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), gridspec_kw={"wspace": 0.22})
for ax, title, file, field, scale in [
    (axes[0], "A    End-to-end tokens per second", "lengths", "tps", 1),
    (axes[1], "B    Cumulative prefix KL  /  × 1,000", "prefixes", "kl", 1000),
]:
    panel(ax, title)
    x = [32, 128, 256, 512, 1024]
    for k, label, c, m in [
        ("bf16", "BF16 Graph", ink, "o"),
        ("qc7__mi", "QC7 + MLP INT8", orange, "s"),
        ("split", "URTC Split", teal, "D"),
    ]:
        if k == "bf16" and file == "prefixes":
            continue
        series = {
            int(r["length"]): float(r[field]) * scale
            for r in rows(file)
            if r["batch"] == "8"
            and r["engine"] == k
            and r.get("split", "test") == "test"
        }
        ax.plot(x, [series[l] for l in x], color=c, marker=m, lw=2.4, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(l) for l in x])
    ax.set_xlabel("Generated tokens  /  log scale")
    if file == "prefixes":
        ax.axhline(2, color=ink, ls="--", lw=1.4, label="KL limit")
        ax.set_ylim(0.8, 3.45)
    ax.legend(
        frameon=False,
        fontsize=10,
        loc="upper left" if file == "lengths" else "upper right",
    )
export(fig, "length")

azure = {r["engine"]: r for r in rows("azure") if r["rate"] == "4"}
order = [
    "qc7",
    "qc7-interactive",
    "split",
    "trt",
    "vllm",
    "vllm-wkv",
    "sglang",
    "sglang-w",
]


def dynamic(field):
    return [float(azure[k][field]) for k in order]


comparison(
    "azure",
    [
        "QC7",
        "QC7 interactive",
        "URTC Split",
        "TensorRT-LLM",
        "vLLM BF16",
        "vLLM W+KV FP8",
        "SGLang BF16",
        "SGLang W FP8",
    ],
    [ink, ink, teal, blue, blue, blue, blue, orange],
    ("A    Throughput  /  tokens per second", dynamic("tps"), 1),
    ("B    Requests meeting SLO  /  %", dynamic("slo_pct"), 2),
)
