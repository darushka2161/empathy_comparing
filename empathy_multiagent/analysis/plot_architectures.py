# analysis/plot_architectures.py
# Draw the EmpathyChain and EmpathyRAG pipelines.

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

# ── Colors ──────────────────────────────────────────────────────────────────
C_INPUT    = "#E8EEF4"
C_LLM      = "#D0E8FF"
C_LLM2     = "#B8D4F5"
C_FAISS    = "#EDE7F6"
C_OUTPUT   = "#DCEDC8"
C_BORDER   = "#455A64"
C_ARROW    = "#37474F"

FONT_MAIN  = dict(fontsize=8.5, fontfamily="DejaVu Sans", color="#1A237E", fontweight="bold")
FONT_SUB   = dict(fontsize=7,   fontfamily="DejaVu Sans", color="#455A64")
FONT_LABEL = dict(fontsize=6.5, fontfamily="DejaVu Sans", color="#546E7A", style="italic")


def box(ax, x, y, w, h, label, sublabel="", color=C_LLM, alpha=1.0, radius=0.04):
    rect = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad=0.01,rounding_size={radius}",
        facecolor=color, edgecolor=C_BORDER, linewidth=1.0, alpha=alpha,
        zorder=3,
    )
    ax.add_patch(rect)
    dy = 0.012 if sublabel else 0
    ax.text(x, y + dy, label, ha="center", va="center", zorder=4, **FONT_MAIN)
    if sublabel:
        ax.text(x, y - 0.045, sublabel, ha="center", va="center", zorder=4, **FONT_LABEL)


def arrow(ax, x0, y0, x1, y1, color=C_ARROW, label="", style="->", lw=1.3, rad=0.0):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=style, color=color, lw=lw,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=2,
    )
    if label:
        mx, my = (x0+x1)/2, (y0+y1)/2
        ax.text(mx + 0.02, my, label, zorder=5, **FONT_LABEL)


def draw_chain(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("EmpathyChain", fontsize=11, fontweight="bold", color="#1A237E", pad=6)
    ax.text(0.5, 0.94, "Sequential cascade  •  4 LLM calls",
            ha="center", fontsize=7.5, color="#546E7A", style="italic",
            transform=ax.transAxes)

    nodes = [
        (0.5, 0.82, "Dialogue Input",   "",                  C_INPUT),
        (0.5, 0.66, "Emotion Classifier","emotion + intensity",C_LLM),
        (0.5, 0.50, "Cause Analyzer",   "cause + need",      C_LLM),
        (0.5, 0.34, "Strategy Selector","strategy + tone",   C_LLM2),
        (0.5, 0.18, "Response Generator","final response",    C_LLM2),
        (0.5, 0.05, "Response",         "",                  C_OUTPUT),
    ]
    W, H = 0.42, 0.09
    for x, y, lbl, sub, col in nodes:
        box(ax, x, y, W, H, lbl, sub, col)

    ys = [n[1] for n in nodes]
    for i in range(len(ys)-1):
        arrow(ax, 0.5, ys[i]-H/2, 0.5, ys[i+1]+H/2)

    # Step numbers
    for i, (_, y, *_) in enumerate(nodes[1:-1], 1):
        ax.text(0.795, y, f"Step {i}", va="center", fontsize=6.5,
                color="#90A4AE", style="italic")


def draw_rag(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("EmpathyRAG", fontsize=11, fontweight="bold", color="#1A237E", pad=6)
    ax.text(0.5, 0.94, "Retrieval-augmented  •  3 LLM calls + vector search",
            ha="center", fontsize=7.5, color="#546E7A", style="italic",
            transform=ax.transAxes)

    W, H = 0.42, 0.09
    nodes = [
        (0.5, 0.84, "Dialogue Input",     "",                     C_INPUT),
        (0.5, 0.70, "Emotion Classifier", "predicted emotion",     C_LLM),
        (0.5, 0.56, "FAISS Retriever",    "top-k similar examples\n(no LLM)", C_FAISS),
        (0.5, 0.42, "Example Analyzer",   "patterns + strategies", C_LLM),
        (0.5, 0.26, "Response Generator", "few-shot + analysis",   C_LLM2),
        (0.5, 0.10, "Response",           "",                      C_OUTPUT),
    ]
    for x, y, lbl, sub, col in nodes:
        box(ax, x, y, W, H, lbl, sub, col)

    ys = [n[1] for n in nodes]
    for i in range(len(ys)-1):
        arrow(ax, 0.5, ys[i]-H/2, 0.5, ys[i+1]+H/2)

    # Training index
    box(ax, 0.87, 0.56, 0.18, 0.08, "Train\nIndex", "", "#EDE7F6", radius=0.05)
    arrow(ax, 0.87-0.09, 0.56, 0.5+W/2, 0.56, label="query", style="-|>")

    ax.text(0.795, 0.70, "LLM ①", va="center", fontsize=6.5, color="#90A4AE", style="italic")
    ax.text(0.795, 0.42, "LLM ②", va="center", fontsize=6.5, color="#90A4AE", style="italic")
    ax.text(0.795, 0.26, "LLM ③", va="center", fontsize=6.5, color="#90A4AE", style="italic")


# ─────────────────────────────────────────────────────────────────────────────
# Render both diagrams
# ─────────────────────────────────────────────────────────────────────────────
def main():
    fig, axes = plt.subplots(1, 2, figsize=(11, 9))
    fig.patch.set_facecolor("#F8F9FA")

    for ax in axes:
        ax.set_facecolor("#FAFBFC")
        for spine in ax.spines.values():
            spine.set_visible(False)

    draw_chain(axes[0])
    draw_rag(axes[1])

    fig.suptitle(
        "Multiagent Architectures for Empathetic Response Generation",
        fontsize=14, fontweight="bold", color="#1A237E", y=1.01,
    )

    # Legend
    legend_items = [
        mpatches.Patch(facecolor=C_INPUT,    edgecolor=C_BORDER, label="Input / Output"),
        mpatches.Patch(facecolor=C_LLM,      edgecolor=C_BORDER, label="LLM Agent"),
        mpatches.Patch(facecolor=C_FAISS,    edgecolor=C_BORDER, label="Vector Retriever (no LLM)"),
        mpatches.Patch(facecolor=C_OUTPUT,   edgecolor=C_BORDER, label="Final Response"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower center", ncol=4,
        bbox_to_anchor=(0.5, -0.04),
        frameon=True, framealpha=0.9,
        fontsize=8.5, edgecolor="#CFD8DC",
    )

    plt.tight_layout(pad=1.5)
    out = Path(__file__).resolve().parents[1] / "outputs" / "architectures.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved: {out}")
    plt.show()


if __name__ == "__main__":
    main()
