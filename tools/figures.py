"""Compile six self-contained LaTeX figures from the published measurements."""

import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
TEX = FIG / "latex"

PREAMBLE = r"""% Generated from evidence/*.csv by tools/figures.py. No external data needed.
\documentclass[tikz,border=6pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{ink}{HTML}{172B45}
\definecolor{muted}{HTML}{52677E}
\definecolor{grid}{HTML}{DEE5EE}
\definecolor{blue}{HTML}{345F97}
\definecolor{berry}{HTML}{A03362}
\definecolor{ochre}{HTML}{AA5912}
\definecolor{slate}{HTML}{7491AF}
\definecolor{tint}{HTML}{FBEEF4}
\begin{document}
\begin{tikzpicture}[text=ink,font=\small]
"""
END = "\\end{tikzpicture}\n\\end{document}\n"


def rows(filename, **filters):
    with (ROOT / "evidence" / (filename + ".csv")).open() as stream:
        return [
            r
            for r in csv.DictReader(stream)
            if all(r[k] == str(v) for k, v in filters.items())
        ]


def value(filename, field, **filters):
    (r,) = rows(filename, **filters)
    if r.get("status", "ok") != "ok":
        raise ValueError(filters)
    v = float(r[field])
    if not math.isfinite(v):
        raise ValueError(filters)
    return v


def node(x, y, text, opts=""):
    return rf"\node[{opts}] at ({x:.4f},{y:.4f}) {{{text}}};" + "\n"


def heading(x, y, key, text):
    return node(
        x,
        y,
        rf"\textcolor{{berry}}{{\textbf{{({key})}}}}\quad\textbf{{{text}}}",
        r"anchor=west,inner sep=0pt,font=\large",
    )


def number(x):
    return f"{x:.8f}".rstrip("0").rstrip(".") or "0"


STYLES = [
    ("ink", "dashed", "o", "white"),
    ("blue", "densely dotted", "square*", "blue"),
    ("berry", "solid", "diamond*", "berry"),
    ("ochre", "dashdotted", "triangle*", "ochre"),
]


def line_style(i):
    c, ls, m, fill = STYLES[i]
    return f"draw={c},{ls},line width={1.6 if i == 2 else 1.1}pt,mark={m},mark size=2.65pt,mark options={{solid,fill={fill},draw={c},line width=0.9pt}}"


def lines(panels, legend, long=False):
    out = ""
    for item, (i, name) in enumerate(legend):
        x = 0.3 + item * 18.0 / len(legend)
        style = line_style(i) if i != 4 else "draw=muted,dashed,line width=1pt"
        out += (
            rf"\draw[{style},mark indices={{2}}] plot coordinates {{({x},6.12) ({x + 0.42},6.12) ({x + 0.84},6.12)}};"
            + "\n"
        )
        out += node(x + 1, 6.12, name, "anchor=west,inner sep=0pt")
    xs = [32, 128, 256, 512, 1024] if long else [1, 4, 8]
    for j, (title, bounds, series) in enumerate(panels):
        x = 1.02 + 9.22 * j
        out += heading(x - 0.9, 5.36, "ab"[j], title)
        settings = (
            "xmode=log,log basis x=2,xmin=25,xmax=1290"
            if long
            else "xmin=0.65,xmax=8.35"
        )
        xlabel = r"Generated tokens ($\log_2$ scale)" if long else "Batch size"
        ticks = ",".join(map(str, xs))
        out += rf"""\begin{{axis}}[
at={{({x}cm,0cm)}},anchor=south west,width=7.35cm,height=4.72cm,scale only axis,
axis lines*=left,axis line style={{draw=grid}},tick style={{draw=none}},
tick label style={{text=muted,font=\small}},xlabel={{{xlabel}}},xlabel style={{text=ink}},
ymajorgrids,grid style={{grid}},scaled ticks=false,clip=false,
{settings},xtick={{{ticks}}},xticklabels={{{ticks}}},{bounds}]
"""
        for i, ys in series:
            points = " ".join(f"({k},{number(v)})" for k, v in zip(xs, ys, strict=True))
            out += rf"\addplot[{line_style(i)}] coordinates {{{points}}};" + "\n"
        if long and j == 1:
            out += (
                r"\addplot[draw=muted,dashed,mark=none] coordinates {(25,2) (1290,2)};"
                + "\n"
            )
        out += "\\end{axis}\n"
    return out


def bars(names, colors, panels):
    """Shared categorical axis and independent zero-based scales."""
    step = 0.58 if len(names) > 6 else 0.76
    out = ""
    for i, (name, color) in enumerate(zip(names, colors, strict=True)):
        y = -step * i
        if color == "berry":
            out += (
                rf"\fill[tint] (0,{y - step * 0.48}) rectangle (18.4,{y + step * 0.48});"
                + "\n"
            )
            name = r"\textbf{" + name + "}"
        out += node(
            0.03,
            y,
            name,
            "anchor=west,inner sep=0pt,text="
            + ("berry" if color == "berry" else "ink"),
        )
    for j, (title, maxval, ticks, values, digits) in enumerate(panels):
        x = 3.87 + j * 7.4
        w = 5.58
        bottom = -step * (len(names) - 0.45)
        out += heading(x, 0.76, "ab"[j], title)
        for t in ticks:
            u = x + t / maxval * w
            out += rf"\draw[grid,line width=.45pt] ({u},.28) -- ({u},{bottom});" + "\n"
            out += node(u, bottom - 0.27, str(t), r"text=muted,font=\footnotesize")
        for i, (v, c) in enumerate(zip(values, colors, strict=True)):
            if not 0 <= v <= maxval:
                raise ValueError((title, v))
            y = -step * i
            u = x + w * v / maxval
            out += rf"\fill[{c}] ({x},{y - 0.155}) rectangle ({u},{y + 0.155});" + "\n"
            text = f"{v:.{digits}f}"
            if c == "berry":
                text = r"\textbf{" + text + "}"
            out += node(
                u + 0.12,
                y,
                text,
                "anchor=west,inner sep=0pt,text="
                + ("berry" if c == "berry" else "ink"),
            )
    return out


def figures():
    batches = (1, 4, 8)
    systems = ["bf16", "qc7", "winner", "vllm-wkv"]
    labels = ["BF16 Graph", "QC7", "URTC", "vLLM W+KV FP8"]

    def fixed(field, scale=1):
        return [
            (i, [scale * value("flagship", field, id=k, batch=b) for b in batches])
            for i, k in enumerate(systems)
        ]

    yield (
        "results",
        lines(
            [
                (
                    "End-to-end throughput (tokens/s)",
                    "ymin=40,ymax=215,ytick={50,100,150,200}",
                    fixed("tps"),
                ),
                (
                    "P95 time to first token (s)",
                    "ymin=0,ymax=5.15,ytick={0,1,2,3,4,5}",
                    fixed("ttft95_ms", 0.001),
                ),
            ],
            list(enumerate(labels)),
        ),
    )
    keys = [
        "bf16",
        "qc7",
        "winner",
        "vllm",
        "vllm-kv",
        "vllm-w",
        "vllm-wkv",
        "sglang",
        "sglang-w",
        "trt",
    ]

    def single(field, scale=1):
        return [scale * value("flagship", field, id=k, batch=1) for k in keys]

    yield (
        "frameworks",
        bars(
            [rows("flagship", id=k, batch=1)[0]["system"] for k in keys],
            [
                "ink",
                "blue",
                "berry",
                "slate",
                "slate",
                "slate",
                "ochre",
                "slate",
                "slate",
                "slate",
            ],
            [
                ("Throughput (tokens/s)", 100, [0, 25, 50, 75, 100], single("tps"), 2),
                (
                    r"KL vs. BF16 ($\times 10^{-3}$)",
                    13,
                    [0, 3, 6, 9, 12],
                    single("kl", 1000),
                    3,
                ),
            ],
        ),
    )

    def eight(field):
        return [
            value("performance", field, split="test", batch=8, engine=k)
            for k in ["bf16", "mi", "qc7", "qc7__mi", "split"]
        ]

    yield (
        "ablation",
        bars(
            ["BF16 Graph", "MLP INT8", "QC7", "QC7 + MLP INT8", "URTC Split"],
            ["ink", "slate", "blue", "ochre", "berry"],
            [
                ("Decode (tokens/s)", 620, [0, 150, 300, 450, 600], eight("decode"), 1),
                ("End-to-end (tokens/s)", 180, [0, 45, 90, 135, 180], eight("tps"), 1),
            ],
        ),
    )
    replay = []
    memory = []
    for i, key in enumerate(systems[:3]):
        ms = []
        gib = []
        for b in batches:
            (k,) = rows("flagship", id=key, batch=b)
            policy = k["policy"]
            ms.append(
                value(
                    "profiles",
                    "graph_median_ms",
                    engine=policy,
                    batch=b,
                    matched=True,
                    graph_launches=127,
                )
            )
            gib.append(
                value(
                    "performance",
                    "device_peak_mib",
                    engine=policy,
                    batch=b,
                    split="test",
                )
                / 1024
            )
        replay.append((i, ms))
        memory.append((i, gib))
    yield (
        "gpu",
        lines(
            [
                (
                    "Median graph replay (ms)",
                    "ymin=5,ymax=21,ytick={6,9,12,15,18,21}",
                    replay,
                ),
                (
                    "Peak GPU memory (GiB)",
                    "ymin=7,ymax=15.5,ytick={8,10,12,14}",
                    memory,
                ),
            ],
            list(enumerate(labels[:3])),
        ),
    )

    def series(k, quality=False):
        return [
            (
                1000
                * value("prefixes", "kl", batch=8, engine=k, split="test", length=l)
                if quality
                else value("lengths", "tps", batch=8, engine=k, length=l)
            )
            for l in [32, 128, 256, 512, 1024]
        ]

    yield (
        "length",
        lines(
            [
                (
                    "End-to-end throughput (tokens/s)",
                    "ymin=0,ymax=460,ytick={0,100,200,300,400}",
                    [(0, series("bf16")), (3, series("qc7__mi")), (2, series("split"))],
                ),
                (
                    r"Cumulative prefix KL ($\times 10^{-3}$)",
                    "ymin=.9,ymax=3.3,ytick={1,1.5,2,2.5,3}",
                    [(3, series("qc7__mi", True)), (2, series("split", True))],
                ),
            ],
            [
                (0, "BF16 Graph"),
                (3, "QC7 + MLP INT8"),
                (2, "URTC Split"),
                (4, "KL limit"),
            ],
            True,
        ),
    )
    keys = [
        "qc7",
        "qc7-interactive",
        "split",
        "trt",
        "vllm",
        "vllm-kv",
        "vllm-w",
        "vllm-wkv",
        "sglang",
        "sglang-w",
    ]

    def azure(field):
        return [value("azure", field, engine=k, rate=4) for k in keys]

    yield (
        "azure",
        bars(
            [
                "QC7",
                "QC7 interactive",
                "URTC Split",
                "TensorRT-LLM",
                "vLLM BF16",
                "vLLM KV FP8",
                "vLLM W FP8",
                "vLLM W+KV FP8",
                "SGLang BF16",
                "SGLang W FP8",
            ],
            ["blue", "blue", "berry"] + ["slate"] * 6 + ["ochre"],
            [
                ("Throughput (tokens/s)", 310, [0, 75, 150, 225, 300], azure("tps"), 1),
                (
                    r"SLO attainment (\%)",
                    100,
                    [0, 25, 50, 75, 100],
                    azure("slo_pct"),
                    2,
                ),
            ],
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex-only", action="store_true")
    args = parser.parse_args()
    TEX.mkdir(parents=True, exist_ok=True)
    for name, body in figures():
        tex = TEX / (name + ".tex")
        tex.write_text(PREAMBLE + body + END)
        if args.tex_only:
            continue
        import pymupdf

        with tempfile.TemporaryDirectory() as d:
            if shutil.which("tectonic"):
                cmd = ["tectonic", "--outdir", d, str(tex)]
            else:
                cmd = [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-output-directory",
                    d,
                    str(tex),
                ]
            subprocess.run(cmd, check=True)
            pdf = Path(d) / (name + ".pdf")
            with pymupdf.open(pdf) as doc:
                assert len(doc) == 1
                doc[0].get_pixmap(dpi=300, alpha=False).save(FIG / (name + ".png"))
            shutil.copyfile(pdf, tex.with_suffix(".pdf"))
        print("Rendered", name, flush=True)


if __name__ == "__main__":
    main()
