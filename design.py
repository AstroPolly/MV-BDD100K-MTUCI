"""Paired exposure schedules and crossed random-effects precision planning."""

from prepare import R, save, labels, key
from spots import plan
import numpy as np, csv, random, math


def schedules():
    a = labels()
    out = []
    for seed in [11, 23, 37]:
        for epoch in range(1, 31):
            for row in csv.DictReader(open(R / "manifest.csv")):
                if row["split"] != "train":
                    continue
                n = row["name"]
                j = int(row["target"])
                uid = f"{seed}/{epoch}/{n}"
                r = random.Random(key(uid))
                ask = r.random() < 0.30
                I = r.uniform(0.30, 0.95)
                A = r.uniform(0.25, 1)
                pos = r.choice(["center", "edge"])
                p = plan(uid, a[n], j, A, I) if ask else {}
                active = pos in p and "random" in p
                for policy, k in [("O", pos), ("C", "random")]:
                    v = p[k] if active else {}
                    out.append(
                        dict(
                            seed=seed,
                            epoch=epoch,
                            name=n,
                            target=j,
                            requested=int(ask),
                            active=int(active),
                            policy=policy,
                            pos=k if active else "clean",
                            profile="linear",
                            I=I,
                            A=A,
                            **{u: v.get(u, "") for u in ("x", "y", "r", "q", "pixels")},
                        )
                    )
    save("schedule", out)


def components(d):
    """d[scene,seed] = hit_O - hit_C. Same set of scenes for every paired seed."""
    x = np.asarray(d, float)
    n, k = x.shape
    if n < 2 or k < 3 or not np.isfinite(x).all():
        raise ValueError("Need >=2 scenes and >=3 independent paired runs")
    residual = x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + x.mean()
    ve = (residual**2).sum() / ((n - 1) * (k - 1))
    return (
        max(0, x.mean(1).var(ddof=1) - ve / k),
        max(0, x.mean(0).var(ddof=1) - ve / n),
        ve,
    )


def width(v, n, k):
    a, b, e = v
    return 1.96 * math.sqrt(a / n + b / k + e / (n * k))


if __name__ == "__main__":
    schedules()
