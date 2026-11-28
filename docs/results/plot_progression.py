import csv
import sys
from datetime import date, datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

S = sys.argv[1] if len(sys.argv) > 1 else str(__import__("pathlib").Path(__file__).parent)
rows = list(csv.DictReader(open(f"{S}/score-progression.csv")))
THEMES = {
    "light": dict(
        surface="#fcfcfb",
        text="#0b0b0b",
        text2="#52514e",
        grid="#e4e3df",
        dev="#2a78d6",
        test="#eb6834",
        floor="#8a8984",
    ),
    "dark": dict(
        surface="#1a1a19",
        text="#f0efec",
        text2="#c3c2b7",
        grid="#34332f",
        dev="#3987e5",
        test="#d95926",
        floor="#8f8e88",
    ),
}
TITLES = {
    "T1": "T1 · single-cell expression forecast",
    "T2": "T2 · spatial expression (heart + embryo)",
    "T3": "T3 · gene-knockout response",
}
for mode, c in THEMES.items():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": c["text"],
            "axes.labelcolor": c["text2"],
            "xtick.color": c["text2"],
            "ytick.color": c["text2"],
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, facecolor=c["surface"])
    for ax, task in zip(axes, ("T1", "T2", "T3")):
        ax.set_facecolor(c["surface"])
        dev = [
            (datetime.fromisoformat(r["date"]), float(r["score"]))
            for r in rows
            if r["task"] == task and r["kind"] == "dev"
        ]
        # keep the running best per day so the ladder shows adopted baselines
        xs, ys = zip(*dev)
        ax.step(
            xs,
            ys,
            where="post",
            color=c["dev"],
            lw=2,
            zorder=3,
        )
        ax.plot([xs[-1]], [ys[-1]], "o", ms=7, color=c["dev"], mec=c["surface"], mew=2, zorder=4)
        tests = [
            (datetime.fromisoformat(r["date"]), float(r["score"]), r["note"])
            for r in rows
            if r["task"] == task and r["kind"] == "test"
        ]
        best = {}
        for d, s, note in tests:
            key = note if task == "T2" else task
            if key not in best or s > best[key][1]:
                best[key] = (d, s)
        for d, s, note in tests:
            final = best[note if task == "T2" else task] == (d, s)
            ax.plot(
                [d],
                [s],
                "D",
                ms=8,
                color=c["test"] if final else c["surface"],
                mec=c["test"] if not final else c["surface"],
                mew=2 if final else 1.6,
                zorder=5,
            )
            if final:
                label = {"heart extrapolation": "heart", "embryo interpolation": "embryo"}.get(
                    note, "test"
                )
                # an earlier attempt drawn right next to this one: move the label past it
                earlier = any(
                    (e, t) != (d, s) and abs((e - d).days) < 2 and abs(t - s) < 3
                    for e, t, _ in tests
                )
                off = {"embryo": (-4, -14), "heart": (0, -13)}.get(
                    label, (-22 if earlier else -9, 0)
                )
                ha = "center" if label in ("embryo", "heart") else "right"
                ax.annotate(
                    f"{label} {s:.1f}",
                    (d, s),
                    xytext=off,
                    textcoords="offset points",
                    fontsize=9,
                    color=c["text"],
                    ha=ha,
                    va="center",
                    bbox=dict(boxstyle="square,pad=0.15", fc=c["surface"], ec="none"),
                    zorder=6,
                )
        ax.axhline(50, color=c["floor"], lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_title(TITLES[task], loc="left", fontsize=11, color=c["text"], pad=8)
        ax.grid(axis="y", color=c["grid"], lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(c["grid"])
        ax.tick_params(length=0)
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set_xlim(date(2026, 10, 29), date(2026, 11, 24))
        # direct labels: final dev and best test
        ax.annotate(
            f"dev {ys[-1]:.1f}",
            (xs[-1], ys[-1]),
            xytext=(0, 9),
            textcoords="offset points",
            fontsize=9,
            color=c["text"],
            ha="center",
        )
    axes[0].set_ylabel("score (50 = copy baseline, 100 = ceiling)")
    axes[0].set_ylim(30, 80)
    axes[0].text(date(2026, 10, 30), 50.8, "copy baseline", fontsize=8, color=c["text2"])
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            color=c["dev"],
            lw=2,
            marker="o",
            ms=5,
            label="local development score of each adopted baseline",
        ),
        Line2D(
            [],
            [],
            color=c["test"],
            lw=0,
            marker="D",
            ms=7,
            mec=c["surface"],
            label="official hidden-test score (board best)",
        ),
        Line2D(
            [],
            [],
            color=c["surface"],
            lw=0,
            marker="D",
            ms=7,
            mec=c["test"],
            mew=1.6,
            label="earlier test attempt",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 1.0),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "svg"):
        fig.savefig(f"{S}/score-progression-{mode}.{ext}", dpi=160, facecolor=c["surface"])
    plt.close(fig)
print("ok")
