"""Descriptive fixed-threshold comparison. Never used to choose a model."""

import numpy as np
from evaluate import stream, models
from learn import write, TAGS, P


def summarize():
    a = np.zeros((len(P["seeds"]), 3, 2, P["sizes"][-1], 4), int)
    for seed, t, i, tag, c, ng, j, rows in stream("test"):
        if c:
            continue
        h = [r[1] for r in rows if r[0] >= 0.25]
        tp = sum(k >= 0 for k in h)
        a[
            P["seeds"].index(seed),
            TAGS.index(t),
            int(tag == "center"),
            i - sum(P["sizes"][:2]),
        ] = [int(j in h), tp, ng - tp, len(h) - tp]
    out = []
    for u, seed in enumerate(P["seeds"]):
        for v, t in enumerate(TAGS):
            for z in [0, 1]:
                ta, tp, fn, fp = a[u, v, z].sum(0)
                d = a[u, v, z, :, 0] - a[u, v, 0, :, 0]
                out.append(
                    dict(
                        seed=seed,
                        variant=t,
                        condition=["clean", "center"][z],
                        hits=ta,
                        recall=ta / a.shape[3],
                        lost=sum(d < 0),
                        gained=sum(d > 0),
                        TP=tp,
                        FN=fn,
                        FP=fp,
                        FPPI=fp / a.shape[3],
                    )
                )
    write("fixed025", out)


if __name__ == "__main__":
    summarize()
