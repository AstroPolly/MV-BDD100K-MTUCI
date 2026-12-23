import numpy as np, json, torch
from stats import csvrows, ap
from learn import F, TAGS, P
from evaluate import stream
from pathlib import Path
from spots import valid


def verify_full():
    s = json.loads((F / "scenes.json").read_text())
    assert len(s) == 492 and len(set(r["name"] for r in s)) == 492
    m = json.loads(Path("full.lock.json").read_text())
    old = json.loads(Path("images.lock.json").read_text())
    assert list(m) == [r["name"] for r in s]
    assert len({v["sha256"] for v in [*old.values(), *m.values()]}) == 620
    for r in s:
        j = r["target"]
        b = r["gt"]
        for p in r["masks"].values():
            if p:
                assert valid(p["x"], p["y"], p["r"], b[:j] + b[j + 1 :])
        if r["split"] == "train":
            assert all(
                r["masks"]["O"][k] == r["masks"]["C"][k]
                for k in ["I", "A", "pixels", "r"]
            )
    tr = csvrows("training")
    assert len(tr) == 450
    for seed in P["seeds"]:
        for e in range(1, 31):
            a = [
                int(r["active"])
                for r in tr
                if int(r["seed"]) == seed and int(r["epoch"]) == e
            ]
            assert len(a) == 3 and a[0] == 0 and a[1] == a[2]
    heads = torch.load(F / "heads.pt", weights_only=True)
    assert heads.shape == (5, 3, 2, 3, 193) and torch.isfinite(heads).all()
    assert torch.unique(heads.flatten(2).reshape(15, -1), dim=0).size(0) == 15
    assert all(float(r["FPPI"]) <= 0.10 for r in csvrows("thresholds"))
    assert len(csvrows("thresholds")) == 30
    rows = csvrows("by_scene")
    assert len(rows) == 18000
    g = {r["name"]: [sum(b[4] == c for b in r["gt"]) for c in (0, 2)] for r in s}
    for r in rows:
        assert int(r["TP"]) + int(r["FN"]) == g[r["name"]][int(r["cls"]) // 2]
    assert len(csvrows("runs")) == 15
    # Verify compressed AP against direct expansion including duplicates and empty scenes.
    scores = [(0.9, 0, 0), (0.8, 1, 1), (0.6, 2, 1), (0.4, 1, 0), (0.3, 0, 1)]
    den = np.array([2, 1, 1])
    counts = np.array([[1, 1, 1], [2, 1, 0], [0, 0, 3], [3, 0, 0]])
    for c, x in zip(counts, ap(scores, den, counts)):
        y = [hit for _, i, hit in scores for _ in range(c[i])]
        tp = np.cumsum(y)
        prec = tp / np.arange(1, len(y) + 1)
        direct = np.mean(
            [max(prec[100 * tp >= j * (c @ den)], default=0) for j in range(101)]
        )
        assert abs(x - direct) < 1e-10
    print(
        "PASS: 492 scenes, 15 heads, 450 epochs, 18000 class/scene records, weighted AP"
    )


if __name__ == "__main__":
    verify_full()
