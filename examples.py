"""Draw paired crops and save the precise IoUs behind each illustration."""

import cv2, json, numpy as np
from prepare import R, D, save
from score import audit, match, iou, link
from spots import apply


def draw():
    out = R / "examples"
    out.mkdir(exist_ok=True)
    cases = []
    seen = set()
    for line in (R / "raw.jsonl").read_text().splitlines():
        d = json.loads(line)
        n = d["name"]
        g = d["gt"]
        j = d["target"]
        p = d["spot"]
        if not p:
            base = d
            continue
        m, ev = audit(d, base, 0)
        old, _ = match(base["pred"], g, 0)
        new, _ = match(d["pred"], g, 0)
        for event in ["cross", "phantom", "loss"]:
            if event in seen:
                continue
            if event == "loss":
                if not m["lost"] or d["pos"] != "center":
                    continue
                prev = next(x["box"] for x in old if x["hit"] == j)
                now = None
                h = j
            else:
                e = next((e for e in ev if e["event"] == event), None)
                if e is None:
                    continue
                now = new[ev.index(e)]["box"]
                k = e["previous"]
                prev = old[k]["box"] if event == "cross" else None
                h = old[k]["hit"] if prev else j
            seen.add(event)
            im = cv2.imread(str(D / n))
            changed, _ = apply(im, p)
            a = now or prev
            cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
            height = min(
                720, max(120, int(2 * (a[3] - a[1])), int(1.3 * (a[2] - a[0])))
            )
            width = min(1280, int(1.65 * height))
            x = max(0, min(1280 - width, int(cx - width / 2)))
            y = max(0, min(720 - height, int(cy - height / 2)))
            frames = []
            for src, preds in [(im, old), (changed, new)]:
                frame = cv2.resize(
                    src[y : y + height, x : x + width],
                    (660, 400),
                    interpolation=cv2.INTER_CUBIC,
                )

                def point(u, v):
                    return round((u - x) * 660 / width), round((v - y) * 400 / height)

                def rect(b, color, t):
                    cv2.rectangle(frame, point(*b[:2]), point(*b[2:4]), color, t)

                for b in g:
                    if b[4] == 0:
                        rect(b, (240, 190, 30), 2)
                cv2.circle(
                    frame,
                    point(p["x"], p["y"]),
                    round(p["r"] * 660 / width),
                    (0, 210, 255),
                    2,
                )
                for pred in preds:
                    rect(
                        pred["box"],
                        (50, 200, 30) if pred["hit"] != None else (20, 25, 240),
                        3,
                    )
                frames.append(frame)
            cv2.imwrite(
                str(out / (event + ".png")),
                np.hstack([frames[0], np.full((400, 8, 3), 255, np.uint8), frames[1]]),
            )
            cases.append(
                dict(
                    case=event,
                    name=n,
                    pos=d["pos"],
                    gt=h,
                    old_iou=iou(prev, g[h]) if prev else "",
                    new_iou=iou(now, g[h]) if now else "",
                    link=link(now, old)[0] if now else "",
                    link_005=(
                        link(now, match(base["pred"], g, 0, 0.05)[0])[0] if now else ""
                    ),
                    old_conf=prev[4] if prev else "",
                    new_conf=now[4] if now else "",
                )
            )
    if cases:
        save("examples", cases)


if __name__ == "__main__":
    draw()
