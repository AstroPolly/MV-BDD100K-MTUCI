"""Independent rerun of the follow-up with the saved heads and thresholds."""

from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
from prepare import BASE, D, get, W
from edge import selected, run
from edge_stats import measure
from edge_switch import flips
from edge_plot import plot, demo


def prepare():
    D.mkdir(exist_ok=True)
    files = json.loads(Path("full.lock.json").read_text())

    def fetch(n):
        q = files[n]
        get(BASE + q["path"], D / n, q["sha256"])

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, [s["name"] for i, s, p in selected()]))
    get(
        W,
        Path("yolov8m.pt"),
        "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5",
    )


if __name__ == "__main__":
    prepare()
    run()
    measure()
    flips()
    plot()
    demo()
