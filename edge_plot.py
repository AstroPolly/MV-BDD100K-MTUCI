"""Quantitative maps. Grid cells follow the physical location on the box."""

from edge import E, selected, paint
from edge_stats import rows, TAGS, C, POS
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

order = ["TL", "top", "TR", "left", "center", "right", "BL", "bottom", "BR"]
labels = ["Б  ·  без пятен", "О  ·  объектное", "С  ·  случайное"]


def plot():
    a = {
        (r["variant"], r["pos"], r["color"]): float(r["recall"])
        for r in rows(E / "cells.csv")
    }
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#f2f6fb", "#94ced1", "#166580", "#103357"]
    )
    fig, axs = plt.subplots(3, 3, figsize=(10.5, 10.1))
    fig.subplots_adjust(
        top=0.87, bottom=0.13, left=0.112, right=0.975, wspace=0.08, hspace=0.10
    )
    fig.text(
        0.055,
        0.958,
        "Полнота обнаружения пешехода, %",
        fontsize=21,
        weight="bold",
        color="#12334d",
    )
    fig.text(
        0.055,
        0.92,
        "48 сцен  /  5 запусков  /  ячейка соответствует положению пятна на рамке",
        fontsize=12,
        color="#45627a",
    )
    values = [a[t, p, c] for t in TAGS for p in order for c in C]
    lo = np.floor(min(values) / 5) * 5
    hi = np.ceil(max(values) / 5) * 5
    for r, c in enumerate(C):
        for j, t in enumerate(TAGS):
            ax = axs[r, j]
            z = np.array([a[t, p, c] for p in order]).reshape(3, 3)
            im = ax.imshow(z, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
            for (y, x), v in np.ndenumerate(z):
                ax.text(
                    x,
                    y,
                    f"{v:.1f}".replace(".", ","),
                    ha="center",
                    va="center",
                    weight="bold",
                    fontsize=16,
                    color="white" if v > lo + 0.52 * (hi - lo) else "#102d46",
                )
            ax.set_xticks([])
            ax.set_yticks([])
            for k in [0.5, 1.5]:
                ax.axhline(k, color="white", lw=2)
                ax.axvline(k, color="white", lw=2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(
                    labels[j], fontsize=14, weight="bold", color="#12334d", pad=9
                )
            if j == 0:
                ax.set_ylabel(
                    ["Нейтральный", "Тёплый", "Холодный"][r],
                    fontsize=14,
                    color=["#546077", "#b04a22", "#13548d"][r],
                    labelpad=14,
                    weight="bold",
                )
    fig.colorbar(
        im, cax=fig.add_axes([0.112, 0.071, 0.862, 0.015]), orientation="horizontal"
    )
    fig.text(
        0.11,
        0.013,
        "Чем темнее ячейка, тем чаще модель находит цель. Шкала общая для всех вариантов.",
        fontsize=10,
        color="#36516a",
    )
    fig.savefig(E / "map.png", dpi=170)
    plt.close(fig)


def demo():
    import cv2

    a = selected()
    # Median target height, then original ordering. No selection by model score.
    i, s, ps = sorted(
        a, key=lambda e: e[1]["gt"][e[1]["target"]][3] - e[1]["gt"][e[1]["target"]][1]
    )[len(a) // 2]
    im = cv2.imread("data/" + s["name"])
    l, t, u, v, _ = s["gt"][s["target"]]
    size = min(720, max(96, 2 * (v - t), 2 * (u - l)))
    x = max(0, min(1280 - size, (l + u - size) // 2))
    y = max(0, min(720 - size, (v + t - size) // 2))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.05, wspace=0.035)
    for ax, (k, c, lab) in zip(
        axes,
        [
            (None, None, "Оригинал"),
            ("TL", "gray", "Угол слева вверху"),
            ("top", "warm", "Сверху · тёплый"),
            ("BR", "cool", "Справа внизу · холодный"),
        ],
    ):
        a = im if k is None else paint(im, ps[k], c)
        ax.imshow(a[y : y + size, x : x + size, ::-1])
        ax.axis("off")
        ax.set_title(lab, fontsize=13)
        ax.add_patch(
            plt.Rectangle(
                (l - x, t - y), u - l, v - t, fill=False, edgecolor="#59eecc", lw=1.4
            )
        )
    fig.savefig(E / "sample.png", dpi=160)
    plt.close(fig)
    (E / "sample.txt").write_text(s["name"])


if __name__ == "__main__":
    plot()
