"""Crossed paired bootstrap. Recompute 101-point AP inside each scene resample."""

import numpy as np, csv, json
from learn import F, P, TAGS, write
from evaluate import stream, models
from collections import defaultdict
from design import components, width


def csvrows(name):
    with (F / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def ap(scores, denom, counts):
    # Stable ties by original scene order and within-scene rank.
    order = sorted(scores, key=lambda q: -q[0])
    if not order:
        return np.zeros(len(counts))
    ids = np.array([x[1] for x in order])
    hits = np.array([x[2] for x in order], bool)
    which = np.where(hits)[0]
    if not len(which):
        return np.zeros(len(counts))
    res = []
    for offset in range(0, len(counts), 128):
        C = counts[offset : offset + 128]
        tot = (C @ denom)[:, None]
        a = C[:, ids]
        rank = np.cumsum(a, axis=1, dtype=np.int32)[:, which]
        add = a[:, which]
        tp = np.cumsum(add, axis=1, dtype=np.int32)
        precision = np.where(add > 0, tp / np.maximum(rank, 1), 0)
        env = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        bins = (100 * tp) // np.maximum(tot, 1) + (tp > 0)
        res.append((np.diff(bins, axis=1, prepend=0) * env).sum(1) / 101)
    return np.concatenate(res)


def ci(a):
    return tuple(float(x) for x in np.percentile(a, [2.5, 97.5]))


def analyze():
    thresholds = {
        (int(r["seed"]), r["variant"], int(r["cls"])): float(r["threshold"])
        for r in csvrows("thresholds")
    }
    scenes = json.loads((F / "scenes.json").read_text())
    n = P["sizes"][2]
    k = len(P["seeds"])
    B = P["bootstrap"]
    stats = []
    scores = defaultdict(list)
    gt = np.zeros((2, n), int)
    a = np.zeros((k, 3, 2, 2, n, 4), int)
    for seed, t, idx, tag, c, ng, j, rows in stream("test"):
        i = idx - len(scenes) + n
        u = P["seeds"].index(seed)
        v = TAGS.index(t)
        z = int(tag == "center")
        threshold = thresholds[seed, t, c]
        pred = [h for p, h, *_ in rows if p >= threshold]
        tp = sum(h >= 0 for h in pred)
        fp = len(pred) - tp
        target = int(j in pred)
        a[u, v, z, c // 2, i] = [tp, ng - tp, fp, target]
        stats.append(
            dict(
                seed=seed,
                variant=t,
                name=scenes[idx]["name"],
                condition=tag,
                cls=c,
                TP=tp,
                FN=ng - tp,
                FP=fp,
                target=target,
            )
        )
        if not z:
            scores[u, v, c // 2].extend((p, i, int(h >= 0)) for p, h, *_ in rows)
            gt[c // 2, i] = ng
    write("by_scene", stats)
    rng = np.random.default_rng(P["bootstrap_seed"])
    C = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.int16)
    S = rng.multinomial(k, np.full(k, 1 / k), size=B).astype(np.int16)
    aps = np.zeros((k, 3, 2))
    boot_ap = np.zeros(B)
    for u in range(k):
        for v in range(3):
            for c in range(2):
                sc = scores[u, v, c]
                aps[u, v, c] = ap(sc, gt[c], np.ones((1, n), int))[0]
                if v:
                    keep = S[:, u] > 0
                    boot_ap[keep] += (
                        (1 if v == 1 else -1)
                        * S[keep, u]
                        * ap(sc, gt[c], C[keep])
                        / (k * 2)
                    )
        print("AP", u, flush=True)
    rows = []
    for u, seed in enumerate(P["seeds"]):
        for v, t in enumerate(TAGS):
            clean = a[u, v, 0, 0, :, 3]
            spot = a[u, v, 1, 0, :, 3]
            tp, fn, fp, hit = a[u, v, 1, 0].sum(0)
            rows.append(
                dict(
                    seed=seed,
                    variant=t,
                    threshold=thresholds[seed, t, 0],
                    clean_hits=clean.sum(),
                    center_hits=hit,
                    losses=(clean > spot).sum(),
                    gains=(spot > clean).sum(),
                    recall=hit / n,
                    TP=tp,
                    FN=fn,
                    FP=fp,
                    FPPI=fp / n,
                    AP_person=aps[u, v, 0],
                    AP_car=aps[u, v, 1],
                    mAP=aps[u, v].mean(),
                )
            )
    write("runs", rows)
    avg = []
    for t in TAGS:
        avg.append(
            dict(
                variant=t,
                **{
                    key: float(np.mean([r[key] for r in rows if r["variant"] == t]))
                    for key in list(rows[0])[2:]
                }
            )
        )
    write("means", avg)

    def delta(col):
        d = a[:, 1, 1, 0, :, col] - a[:, 2, 1, 0, :, col]
        return d.T, (np.einsum("bi,ji,bj->b", C, d, S) / (n * k))

    D, br = delta(3)
    df, bf = delta(2)
    v = components(D)
    results = []
    for key, point, boot, factor in [
        ("recall_pp", D.mean(), br, 100),
        ("mAP_pp", (aps[:, 1] - aps[:, 2]).mean(), boot_ap, 100),
        ("FPPI", df.mean(), bf, 1),
    ]:
        lo, hi = ci(boot * factor)
        results.append(dict(metric=key, O_minus_C=point * factor, lower=lo, upper=hi))
    write("contrasts", results)
    (F / "precision.json").write_text(
        json.dumps(
            dict(
                scene=v[0],
                run=v[1],
                residual=v[2],
                halfwidth=width(v, n, k),
                supported=all(
                    r["lower"] >= lim
                    for r, lim in zip(results, P["decision_lower_bounds_pp"])
                ),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    analyze()
