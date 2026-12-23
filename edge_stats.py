"""Reproduce all exploratory results without a model or JPEG downloads."""

from edge import E, F, write, selected, colors, candidates
import json, csv, numpy as np
from score import match
from spots import valid

TAGS = ["B", "O", "C"]
SEEDS = [11, 23, 37, 53, 71]
POS = ["center", "top", "bottom", "left", "right", "TL", "TR", "BL", "BR"]
C = list(colors)


def rows(name):
    with name.open() as f:
        return list(csv.DictReader(f))


def measure():
    a = selected()
    N = len(a)
    assert N == 48 and sum(len(p) == 9 for i, s, p in candidates()) == 182
    for _, s, ps in a:
        assert len({v["pixels"] for v in ps.values()}) == 1
        assert (
            ps["top"]["q"] == ps["bottom"]["q"] and ps["left"]["q"] == ps["right"]["q"]
        )
        assert len({ps[k]["q"] for k in POS[5:]}) == 1
    for c in colors.values():
        assert abs(c @ [0.0722, 0.7152, 0.2126] - 210) < 1e-8
    names = {s["name"]: j for j, (_, s, p) in enumerate(a)}
    ids = {i: j for j, (i, s, p) in enumerate(a)}
    original = np.full((3, N, 5, 2, 4), -1, int)
    for r in rows(F / "by_scene.csv"):
        if r["cls"] != "0" or r["name"] not in names:
            continue
        original[
            TAGS.index(r["variant"]),
            names[r["name"]],
            SEEDS.index(int(r["seed"])),
            int(r["condition"] == "center"),
        ] = [int(r[k]) for k in ["target", "TP", "FN", "FP"]]
    assert original.min() >= 0
    thresholds = {
        (int(r["seed"]), r["variant"]): float(r["threshold"])
        for r in rows(F / "thresholds.csv")
        if r["cls"] == "0"
    }
    arr = np.full((3, N, 5, 9, 3, 4), -1, int)
    out = []
    for line in (E / "predictions.jsonl").read_text().splitlines():
        i, k, c, seed, v, records = json.loads(line)
        j = ids[i]
        s = a[j][1]
        boxes = [b for b, h in records]
        pairs, fn = match(boxes, s["gt"], 0, thresholds[seed, v])
        assert [r["hit"] for r in pairs] == [h for b, h in records]
        hits = [h for b, h in records if h != None]
        tp = len(hits)
        fp = len(records) - tp
        hit = int(s["target"] in hits)
        loc = TAGS.index(v), j, SEEDS.index(seed), POS.index(k), C.index(c)
        assert arr[loc][0] == -1
        arr[loc] = [hit, tp, fn, fp]
        out.append(
            dict(
                name=s["name"],
                seed=seed,
                variant=v,
                pos=k,
                color=c,
                target=hit,
                TP=tp,
                FN=fn,
                FP=fp,
            )
        )
    assert arr.min() >= 0 and len(out) == 19440
    write("by_scene", out)
    tab = []
    groups = []
    for v, tag in enumerate(TAGS):
        clean = original[v, :, :, 0, 0]

        def cell(k, c, y):
            h = y[:, :, :, 0]
            return dict(
                variant=tag,
                pos=k,
                color=c,
                recall=100 * h.mean(),
                lost=100
                * ((clean[:, :, None] == 1) & (h == 0)).sum()
                / (clean.sum() * h.shape[2]),
                gains=100 * ((clean[:, :, None] == 0) & (h == 1)).mean(),
                TP=y[:, :, :, 1].mean() * N,
                FN=y[:, :, :, 2].mean() * N,
                FPPI=y[:, :, :, 3].mean(),
            )

        for j, z in enumerate(["clean", "white"]):
            tab.append(cell(z, "reference", original[v, :, :, j : j + 1, :]))
        for ix, k in enumerate(POS):
            for ic, c in enumerate(C):
                tab.append(cell(k, c, arr[v, :, :, ix, ic : ic + 1, :]))
            tab.append(cell(k, "mean", arr[v, :, :, ix, :, :]))
        for group, g in [
            ("center", [0]),
            ("sides", [1, 2, 3, 4]),
            ("corners", [5, 6, 7, 8]),
            ("all", list(range(9))),
        ]:
            for ic, c in enumerate(C + ["mean"]):
                y = arr[v][:, :, g, :, :]
                if ic < 3:
                    y = y[:, :, :, ic : ic + 1, :]
                groups.append(cell(group, c, y.reshape(N, 5, -1, 4)))
    write("cells", tab)
    write("groups", groups)
    rng = np.random.default_rng(20261222)
    sw = rng.multinomial(N, np.full(N, 1 / N), size=10000) / N
    rw = rng.multinomial(5, np.full(5, 0.2), size=10000) / 5

    def summarize(key, d, tag):
        z = np.einsum("bi,bj,ij->b", sw, rw, d) * 100
        lo, hi = np.percentile(z, [2.5, 97.5])
        return dict(variant=tag, comparison=key, pp=d.mean() * 100, lo=lo, hi=hi)

    results = []
    for v, tag in enumerate(TAGS):
        h = arr[v, :, :, :, :, 0]
        avg = h.mean(3)
        for k, d in [
            ("top-bottom", avg[:, :, 1] - avg[:, :, 2]),
            ("left-right", avg[:, :, 3] - avg[:, :, 4]),
            ("upper-lower corners", avg[:, :, 5:7].mean(2) - avg[:, :, 7:9].mean(2)),
            ("sides-center", avg[:, :, 1:5].mean(2) - avg[:, :, 0]),
            ("corners-center", avg[:, :, 5:].mean(2) - avg[:, :, 0]),
            ("warm-cool", (h[:, :, :, 1] - h[:, :, :, 2]).mean(2)),
            ("warm-gray", (h[:, :, :, 1] - h[:, :, :, 0]).mean(2)),
            ("cool-gray", (h[:, :, :, 2] - h[:, :, :, 0]).mean(2)),
        ]:
            results.append(summarize(k, d, tag))
    for group, g in [
        ("center", [0]),
        ("sides", [1, 2, 3, 4]),
        ("corners", [5, 6, 7, 8]),
        ("all", list(range(9))),
    ]:
        diff = (arr[1] - arr[2])[:, :, :, :, 0]
        results.append(summarize(group, diff[:, :, g, :].mean((2, 3)), "O-C"))
    write("contrasts", results)
    print("PASS", len(out), "model inputs with matching predictions")


if __name__ == "__main__":
    measure()
