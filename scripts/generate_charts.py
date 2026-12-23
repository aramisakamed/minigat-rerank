"""Generate reproducible publication-grade SVG and PNG charts for README & launch posts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("docs/assets")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#d4d4d8",
            "axes.labelcolor": "#18181b",
            "axes.titlecolor": "#09090b",
            "xtick.color": "#3f3f46",
            "ytick.color": "#3f3f46",
            "grid.color": "#e4e4e7",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
        }
    )


def build_latency_vs_recall_chart() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.5), dpi=180)

    # Highlight the CPU-first sweet spot (<15ms, >68% recall)
    ax.axvspan(0.7, 15.0, ymin=0.64, ymax=1.0, color="#dcfce7", alpha=0.55, zorder=0)
    ax.text(
        0.82,
        70.5,
        "CPU-First Sweet Spot (<15 ms, High Recall)",
        fontsize=8.4,
        fontweight="bold",
        color="#166534",
        va="bottom",
    )

    # (label, p50_ms, recall_clean, recall_noisy, size_mb, color, offset_clean, offset_noisy)
    points = [
        ("BM25", 1.01, 35.3, 21.7, 0.2, "#71717a", (10, 14), None),
        ("BM25 + 4-Head PPR", 1.32, 31.7, 20.0, 0.2, "#f59e0b", (24, -12), None),
        ("MiniGAT Ultra-Light\n(1.12 MB ONNX)", 2.62, 100.0, 81.1, 1.12, "#16a34a", (14, -14), (14, -3)),
        ("MiniGAT Hybrid\n(23.1 MB ONNX)", 279.0, 100.0, 78.9, 23.1, "#2563eb", (-132, -16), (14, -3)),
        ("MiniLM-L-6-v2 INT8\n(22.0 MB)", 736.2, 30.6, 2.8, 22.0, "#a855f7", (-128, 10), (12, -2)),
        ("BGE-reranker-v2-m3\n(568M, 1.14 GB BF16)", 16344.0, 58.3, None, 1136.0, "#dc2626", (-160, 18), None),
    ]

    for label, lat, r_clean, r_noisy, size_mb, color, off_c, off_n in points:
        msize = max(85.0, min(680.0, 90.0 + 48.0 * np.log1p(size_mb)))
        ax.scatter(lat, r_clean, s=msize, color=color, edgecolors="#18181b", linewidth=1.2, zorder=4)
        ax.annotate(
            f"{label}\n{r_clean:.1f}% @ {lat:.1f} ms" if lat < 100 else f"{label}\n{r_clean:.1f}% @ {lat:,.0f} ms",
            xy=(lat, r_clean),
            xytext=off_c,
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if "MiniGAT" in label else "normal",
            color="#09090b",
            arrowprops={"arrowstyle": "-", "color": "#a1a1aa", "lw": 0.8},
        )
        if r_noisy is not None:
            ax.scatter(
                lat,
                r_noisy,
                s=max(55.0, msize * 0.45),
                marker="D",
                color=color,
                alpha=0.60,
                edgecolors="#18181b",
                linewidth=0.9,
                zorder=3,
            )
            ax.plot([lat, lat], [r_noisy, r_clean], linestyle=":", color=color, alpha=0.55, lw=1.2, zorder=2)
            if off_n is not None:
                lbl = f"Noisy Stress: {r_noisy:.1f}%"
                ax.annotate(
                    lbl,
                    xy=(lat, r_noisy),
                    xytext=off_n,
                    textcoords="offset points",
                    fontsize=7.9,
                    color=color,
                    fontweight="bold",
                )

    ax.set_xscale("log")
    ax.set_xlim(0.7, 36000)
    ax.set_ylim(-5, 110)
    ax.set_xlabel("CPU Latency P50 per Query — ms (log scale, lower is better)", fontweight="bold")
    ax.set_ylabel("Multi-Hop + Temporal Recall@3 (%)", fontweight="bold")
    fig.suptitle(
        "MiniGAT-Rerank: CPU Latency vs. Multi-Hop + Temporal Recall@3",
        fontsize=12.2,
        fontweight="bold",
        y=0.97,
    )
    ax.set_title(
        "Circles = Clean Graph Holdout (n=360)   |   Diamonds = Noisy Stress Test (20% Edge Drop + Paraphrased)",
        fontsize=9.2,
        color="#52525b",
        pad=10,
    )
    ax.grid(True, which="both", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_DIR / "latency_vs_recall.svg", format="svg")
    fig.savefig(OUT_DIR / "latency_vs_recall.png", format="png", dpi=180)
    plt.close(fig)


def build_safety_ablation_chart() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=180)

    # Panel A: Deprecated/Contradicted leakage in Top-3 (Structured Temporal Holdout)
    models_a = [
        "BM25",
        "MiniLM-L-6-v2\n(ONNX INT8)",
        "BGE-v2-m3\n(568M BF16)",
        "MiniGAT\nUltra-Light",
        "MiniGAT\nHybrid",
    ]
    dep_vals = [100.0, 96.5, 100.0, 0.0, 0.0]
    colors_a = ["#ef4444", "#f97316", "#dc2626", "#16a34a", "#2563eb"]
    y_a = np.arange(len(models_a))
    bars_a = ax1.barh(y_a, dep_vals, color=colors_a, edgecolor="#18181b", linewidth=0.8, height=0.58)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(models_a, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Deprecated / Contradicted Leak in Top-3 (% ↓)", fontweight="semibold")
    ax1.set_title("A. Temporal & Contradiction Safety\n(Lower is Better — Zero Stale Context)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, v in zip(bars_a, dep_vals):
        ax1.text(
            v + 2.2,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%" + ("  ✓ ZERO LEAK" if v == 0.0 else ""),
            va="center",
            fontsize=8.6,
            fontweight="bold" if v == 0.0 else "normal",
            color="#15803d" if v == 0.0 else "#18181b",
        )

    # Panel B: Public Multi-Hop (HotpotQA + MuSiQue + MultiHop-RAG, n=375) R@3 vs FPIR
    models_b = [
        "MiniGAT\n(No Abstain)",
        "BM25 +\n4-Head PPR",
        "MiniGAT\nUltra-Light v2",
        "MiniLM-L-6-v2\n(Pure)",
        "MiniGAT\nHybrid v2",
    ]
    r3_vals = [1.9, 6.7, 47.0, 52.6, 61.0]
    fpir_vals = [3.8, 7.7, 0.0, 3.8, 0.0]

    x_b = np.arange(len(models_b))
    w = 0.36
    b1 = ax2.bar(x_b - w / 2, r3_vals, width=w, label="Multi+Temp R@3 (% ↑)", color="#2563eb", edgecolor="#18181b", linewidth=0.8)
    b2 = ax2.bar(x_b + w / 2, fpir_vals, width=w, label="OOD FPIR (% ↓, target <5%)", color="#ef4444", edgecolor="#18181b", linewidth=0.8)
    ax2.axhline(5.0, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.75, label="FPIR Target (5%)")

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(models_b, fontsize=8.4)
    ax2.set_ylim(0, 76)
    ax2.set_ylabel("Percentage (%)", fontweight="semibold")
    ax2.set_title("B. Public Multi-Hop Holdout (n=375)\nRecall@3 vs. Unanswerable FPIR & Abstention Ablation", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, fontsize=8.0, loc="upper left")

    for bar, v in zip(b1, r3_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for bar, v in zip(b2, fpir_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.4,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#15803d" if v == 0.0 else "#991b1b",
            fontweight="bold" if v == 0.0 else "normal",
        )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "safety_ablation.svg", format="svg")
    fig.savefig(OUT_DIR / "safety_ablation.png", format="png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    build_latency_vs_recall_chart()
    build_safety_ablation_chart()
    for p in sorted(OUT_DIR.iterdir()):
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
