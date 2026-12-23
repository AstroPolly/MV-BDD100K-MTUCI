"""Exploratory paired follow-up. Fixed test targets, heads and thresholds."""

from pathlib import Path
import csv, json, math
import numpy as np
from spots import valid, patch

E = Path("edge")
E.mkdir(exist_ok=True)
F = Path("full")


def positions(s):
    j = s["target"]
    b = s["gt"]
    l, t, u, v, _ = b[j]
    x, y = (l + u) // 2 + 0.5, (t + v) // 2 + 0.5
    r = s["masks"]["center"]["r"]
    out = {}
    for name, a, h in [
        ("center", x, y),
        ("top", x, t - 0.5),
        ("bottom", x, v + 0.5),
        ("left", l - 0.5, y),
        ("right", u + 0.5, y),
        ("TL", l - 0.5, t - 0.5),
        ("TR", u + 0.5, t - 0.5),
        ("BL", l - 0.5, v + 0.5),
        ("BR", u + 0.5, v + 0.5),
    ]:
        if not valid(a, h, r, b[:j] + b[j + 1 :]):
            continue
        dx, dy, rho = patch(r)
        keep = rho < 1
        q = int(
            ((dx + a >= l) & (dx + a < u) & (dy + h >= t) & (dy + h < v) & keep).sum()
        ) / ((u - l) * (v - t))
        out[name] = dict(x=a, y=h, r=r, q=q, pixels=int(keep.sum()))
    return out


def candidates():
    return [
        (i, s, positions(s))
        for i, s in enumerate(json.loads((F / "scenes.json").read_text()))
        if s["split"] == "test"
    ]


# BGR vectors, same luma computed on encoded RGB before rounding.
colors = {
    k: np.array([210 - d, 210 - (0.2126 - 0.0722) * d / 0.7152, 210 + d])
    for k, d in [("gray", 0), ("warm", 45), ("cool", -45)]
}


def selected():
    return [(i, s, p) for i, s, p in candidates() if len(p) == 9][:48]


def paint(im, p, c):
    xx, yy, rho = patch(p["r"])
    g = 0.95 * (1 + np.cos(np.pi * np.minimum(1, rho))) / 2
    idx = (yy + int(p["y"]), xx + int(p["x"]))
    a = im[idx].astype(float)
    out = im.copy()
    out[idx] = np.rint(a + (colors[c] - a) * g[:, :, None]).astype("uint8")
    return out


def write(name, rows):
    with (E / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    import torch, cv2, time
    from ultralytics import YOLO
    from torchvision.ops import nms
    from score import match
    from evaluate import models

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    m = (
        YOLO("yolov8m.pt")
        .model.eval()
        .fuse(verbose=False)
        .to(memory_format=torch.channels_last)
    )
    feats = []
    for h in m.model[-1].cv3:
        h[-1].register_forward_pre_hook(
            lambda module, inputs: feats.append(inputs[0].flatten(2)[0].T)
        )
    W = torch.load(F / "heads.pt", weights_only=True).flatten(0, 1)[:, 0]
    T = {
        (int(r["seed"]), r["variant"]): float(r["threshold"])
        for r in csv.DictReader(open(F / "thresholds.csv"))
        if r["cls"] == "0"
    }
    a = selected()
    assert len(a) == 48
    write(
        "masks",
        [
            dict(i=i, name=s["name"], pos=k, **p)
            for i, s, ps in a
            for k, p in ps.items()
        ],
    )
    start = time.time()
    with torch.inference_mode(), (E / "predictions.jsonl").open("w") as f:
        for ii, (i, s, ps) in enumerate(a):
            im = cv2.imread("data/" + s["name"])
            for k, p in ps.items():
                for color in colors:
                    img = paint(im, p, color)
                    img = cv2.copyMakeBorder(
                        cv2.resize(img, (640, 360)),
                        12,
                        12,
                        0,
                        0,
                        cv2.BORDER_CONSTANT,
                        value=(114, 114, 114),
                    )
                    t = (
                        torch.from_numpy(img[:, :, ::-1].copy())
                        .permute(2, 0, 1)[None]
                        .float()
                        / 255
                    )
                    feats.clear()
                    pred = m(t)[0][0].T
                    ids = pred[:, 4].topk(96).indices
                    scale = torch.cat(
                        [torch.full((len(v),), j) for j, v in enumerate(feats)]
                    )[ids]
                    x = torch.cat([torch.cat(feats)[ids], torch.ones(96, 1)], 1)
                    b = pred[ids, :4]
                    lo = b[:, :2] - b[:, 2:] * 0.5
                    hi = lo + b[:, 2:]
                    box = (torch.cat([lo, hi], 1) - torch.tensor([0, 12, 0, 12])) * 2
                    box[:, ::2].clamp_(0, 1280)
                    box[:, 1::2].clamp_(0, 720)
                    validbox = (box[:, 2] > box[:, 0]) & (box[:, 3] > box[:, 1])
                    scores = (
                        torch.einsum("kf,nlf->nkl", x, W)
                        .gather(-1, scale[None, :, None].expand(len(W), -1, -1))
                        .squeeze(-1)
                        .sigmoid()
                    )
                    for z, (seed, v) in enumerate(models()):
                        score = scores[z]
                        ok = torch.where(validbox & (score >= T[seed, v]))[0]
                        keep = ok[nms(box[ok], score[ok], 0.70)]
                        boxes = [
                            [*box[j].tolist(), float(score[j]), 0]
                            for j in keep.tolist()
                        ]
                        matches, fn = match(boxes, s["gt"], 0, T[seed, v])
                        print(
                            json.dumps(
                                [
                                    i,
                                    k,
                                    color,
                                    seed,
                                    v,
                                    [[r["box"], r["hit"]] for r in matches],
                                ]
                            ),
                            file=f,
                        )
            f.flush()
            print(ii + 1, round(time.time() - start), flush=True)


if __name__ == "__main__":
    run()
