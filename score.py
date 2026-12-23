"""Recompute tables from raw detections. No model required."""

import json, math, statistics
from prepare import save, R


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def iou(a, b):
    u = math.prod(max(0, min(a[i + 2], b[i + 2]) - max(a[i], b[i])) for i in (0, 1))
    return u / (area(a) + area(b) - u)


def match(pred, gt, c, thr=0.25):
    free = {i for i, b in enumerate(gt) if b[4] == c}
    out = []
    for b in sorted(
        (b for b in pred if b[5] == c and b[4] >= thr), key=lambda b: -b[4]
    ):
        z, j = max(((iou(b, gt[j]), -j) for j in free), default=(0, 0))
        hit = -j if z >= 0.5 else None
        if hit is not None:
            free.remove(hit)
        out.append(dict(box=b, hit=hit, iou=z))
    return out, len(free)


def local(b, p, gt):
    x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return bool(
        p
        and math.hypot(x - p["x"], y - p["y"]) < p["r"]
        and not any(l <= x < u and t <= y < v for l, t, u, v, _ in gt)
    )


def link(b, old):
    return max(((iou(b, a["box"]), i) for i, a in enumerate(old)), default=(0, -1))


def audit(d, base, c, thr=0.25):
    gt = d["gt"]
    p = d["spot"]
    j = d["target"]
    new, fn = match(d["pred"], gt, c, thr)
    old, _ = match(base["pred"], gt, c, thr)

    def found(a):
        return int(any(x["hit"] == j for x in a))

    def count(a):
        return sum(x["hit"] is None and local(x["box"], p, gt) for x in a)

    details = []
    phantoms = 0
    for x in new:
        b = x["box"]
        z, k = link(b, old)
        event = "TP" if x["hit"] is not None else "FP"
        if event == "FP" and p:
            if z >= 0.30:
                h = old[k]["hit"]
                event = "cross" if h is not None and iou(b, gt[h]) < 0.5 else "linked"
            elif local(b, p, gt):
                event = "phantom"
                phantoms += 1
            else:
                event = "unlinked"
        details.append(
            dict(
                name=d["name"],
                pos=d["pos"],
                cls=c,
                event=event,
                gt=x["hit"],
                best_free_iou=x["iou"],
                previous=k,
                link_iou=z,
                **dict(zip(["x1", "y1", "x2", "y2", "score"], b))
            )
        )
    tp = sum(x["hit"] is not None for x in new)
    return (
        dict(
            name=d["name"],
            split=d["split"],
            pos=d["pos"],
            cls=c,
            TP=tp,
            FN=fn,
            FP=len(new) - tp,
            target=found(new),
            lost=max(0, found(old) - found(new)),
            gain=max(0, found(new) - found(old)),
            before=count(old),
            after=count(new),
            phantom=phantoms,
        ),
        details,
    )


def summarize():
    rows = []
    events = []
    groups = {}
    for line in (R / "raw.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["pos"] == "clean":
            base = d
        assert base["name"] == d["name"]
        for c in (0, 2):
            row, e = audit(d, base, c)
            rows.append(row)
            events.extend(e)
            for group, flag, positions in [
                ("map", d["full"], ["clean", "center", "edge", "near", "background"]),
                ("central", d["pair"], ["clean", "center", "random"]),
                ("bg", bool(d["pos"] == "background"), ["background"]),
            ]:
                if flag and d["pos"] in positions:
                    groups.setdefault((group, d["split"], c, d["pos"]), []).append(row)
    out = []
    for (g, s, c, p), a in groups.items():
        totals = {k: sum(x[k] for x in a) for k in list(a[0])[4:]}
        out.append(
            dict(
                group=g,
                split=s,
                cls=c,
                pos=p,
                n=len(a),
                **totals,
                FPPI=totals["FP"] / len(a),
                delta_local=(totals["after"] - totals["before"]) / len(a),
                sd_scene=(
                    statistics.stdev(x["gain"] - x["lost"] for x in a)
                    if c == 0 and len(a) > 1
                    else ""
                )
            )
        )
    save("metrics", rows)
    save("events", events)
    save("summary", out)


if __name__ == "__main__":
    summarize()
