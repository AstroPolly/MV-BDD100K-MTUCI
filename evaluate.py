"""Held-out evaluation. Thresholds are frozen in a separate file before test inference."""

import torch, json, gzip, math
from torchvision.ops import nms, box_iou
from learn import P, TAGS, F, read, write
from collections import defaultdict


def models():
    return [(seed, t) for seed in P["seeds"] for t in TAGS]


def detect(split):
    torch.set_num_threads(1)
    w = torch.load(F / "heads.pt", weights_only=True).flatten(0, 1)
    scenes = json.loads((F / "scenes.json").read_text())
    with gzip.open(F / (split + ".jsonl.gz"), "wt") as f:
        for i, s in enumerate(scenes):
            if s["split"] != split:
                continue
            for tag in s["masks"]:
                x, scale, boxes = read(i, tag)
                probs = (
                    torch.einsum("ckf,nclf->nckl", x, w)
                    .gather(-1, scale[None, :, :, None].expand(len(w), -1, -1, -1))
                    .squeeze(-1)
                    .sigmoid()
                )
                for j, c in enumerate([0, 2]):
                    ids = [k for k, b in enumerate(s["gt"]) if b[4] == c]
                    gt = torch.tensor(
                        [s["gt"][k][:4] for k in ids], dtype=torch.float32
                    ).reshape(-1, 4)
                    b = boxes[j]
                    overlap = box_iou(b, gt)
                    valid = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
                    for m, (seed, t) in enumerate(models()):
                        score = probs[m, j]
                        eligible = torch.where(valid & (score >= P["floor"]))[0]
                        keep = eligible[nms(b[eligible], score[eligible], P["nms"])]
                        free = set(range(len(ids)))
                        rows = []
                        for k in keep.tolist():
                            best = max(
                                free,
                                key=lambda a: (float(overlap[k, a]), -a),
                                default=None,
                            )
                            hit = -1
                            if best is not None and overlap[k, best] >= P["match"]:
                                free.remove(best)
                                hit = ids[best]
                            rows.append([float(score[k]), hit, *b[k].tolist()])
                        print(
                            json.dumps(
                                [seed, t, i, tag, c, len(ids), s["target"], rows],
                                separators=(",", ":"),
                            ),
                            file=f,
                        )
            if i % 50 == 0:
                print(split, i, flush=True)


def stream(split):
    with gzip.open(F / (split + ".jsonl.gz"), "rt") as f:
        for line in f:
            yield json.loads(line)


def calibrate():
    groups = defaultdict(list)
    N = P["sizes"][1]
    for seed, t, i, tag, c, ng, j, rows in stream("cal"):
        g = groups[seed, t, c]
        for score, h, *_ in rows:
            g.append((score, int(h < 0), int(h == j if c == 0 else h >= 0)))
    out = []
    for (seed, t, c), g in sorted(groups.items()):
        total = fp = 0
        best = (0, 1.01, 0)
        a = sorted(g, reverse=True)
        for k, (p, f, h) in enumerate(a):
            total += h
            fp += f
            if fp / N > P["cal_fppi"]:
                break
            if k + 1 < len(a) and a[k + 1][0] == p:
                continue
            if total > best[0]:
                best = (total, p, fp)
        out.append(
            dict(
                seed=seed,
                variant=t,
                cls=c,
                threshold=best[1],
                hits=best[0],
                fp=best[2],
                FPPI=best[2] / N,
            )
        )
    assert len(out) == 30
    write("thresholds", out)


def evaluate():
    detect("cal")
    calibrate()
    detect("test")


if __name__ == "__main__":
    evaluate()
