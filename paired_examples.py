"""Save one stable illustrative test pair in each direction, if present."""

import json, cv2, numpy as np
from learn import F, P, write
from evaluate import stream
from stats import csvrows
from cohort import D
from spots import apply


def examples():
    scenes = json.loads((F / "scenes.json").read_text())
    t = {
        (int(r["seed"]), r["variant"]): float(r["threshold"])
        for r in csvrows("thresholds")
        if r["cls"] == "0"
    }
    hits = {}
    boxes = {}
    for seed, v, i, tag, c, ng, j, rows in stream("test"):
        if tag != "center" or c or v == "B":
            continue
        p = [row for row in rows if row[0] >= t[seed, v] and row[1] == j]
        hits[seed, v, i] = bool(p)
        boxes[seed, v, i] = p
    out = []
    for winner, other in [("O", "C"), ("C", "O")]:

        def wins(i):
            return [
                seed
                for seed in P["seeds"]
                if hits[seed, winner, i] and not hits[seed, other, i]
            ]

        ids = [i for i, s in enumerate(scenes) if s["split"] == "test"]
        i = max(ids, key=lambda i: len(wins(i)))
        if not wins(i):
            continue
        s = scenes[i]
        n = s["name"]
        j = s["target"]
        b = s["gt"][j]
        seed = wins(i)[0]
        im = cv2.imread(str(D / n))
        img, _ = apply(im, s["masks"]["center"])
        h = min(720, max(144, (b[3] - b[1]) * 2))
        x = max(0, min(1280 - h, (b[0] + b[2] - h) // 2))
        y = max(0, min(720 - h, (b[1] + b[3] - h) // 2))
        views = []
        for v in ["original", "O", "C"]:
            a = cv2.resize(
                (im if v == "original" else img)[y : y + h, x : x + h], (384, 384)
            )

            def rect(r, col):
                cv2.rectangle(
                    a,
                    tuple(round((u - off) * 384 / h) for u, off in zip(r[:2], (x, y))),
                    tuple(round((u - off) * 384 / h) for u, off in zip(r[2:4], (x, y))),
                    col,
                    2,
                )

            rect(b, (238, 181, 15))
            label = v
            if v != "original":
                for p in boxes[seed, v, i]:
                    rect(p[2:], (0, 230, 70))
                label += " TP" if hits[seed, v, i] else " FN"
            a = cv2.copyMakeBorder(
                a, 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(40, 35, 25)
            )
            cv2.putText(
                a, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (255, 255, 255), 2
            )
            views.append(a)
        assert cv2.imwrite(str(F / f"example_{winner}.png"), np.hstack(views))
        out.append(
            dict(
                name=n,
                winner=winner,
                seed=seed,
                target=j,
                pairs_won=len(wins(i)),
                score=boxes[seed, winner, i][0][0],
                threshold=t[seed, winner],
            )
        )
    if out:
        write("examples", out)


if __name__ == "__main__":
    examples()
