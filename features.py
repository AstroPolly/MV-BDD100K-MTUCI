"""Extract pre-logit features of the frozen YOLOv8m model. No GT-based proposal selection."""

import json, cv2, numpy as np, torch, time
from ultralytics import YOLO
from cohort import F, D, Path
from spots import apply

K = 96
CACHE = Path("cache")


def extract(wait=False):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True)
    model = (
        YOLO("yolov8m.pt")
        .model.eval()
        .fuse(verbose=False)
        .to(memory_format=torch.channels_last)
    )
    heads = model.model[-1].cv3
    x = []

    def hook(module, inputs):
        x.append(inputs[0].flatten(2)[0].T)

    init = []
    for h in heads:
        h[-1].register_forward_pre_hook(hook)
        init.append(
            torch.cat([h[-1].weight.data[:, :, 0, 0], h[-1].bias.data[:, None]], 1)[
                [0, 2]
            ]
        )
    torch.save(torch.stack(init, 1), CACHE / "init.pt")
    scenes = json.loads((F / "scenes.json").read_text())
    start = time.time()
    with torch.inference_mode():
        for i, s in enumerate(scenes):
            n = s["name"]
            if wait:
                while not (D / n).exists():
                    time.sleep(1)
            im = cv2.imread(str(D / n))
            assert im.shape == (720, 1280, 3)
            for tag, p in s["masks"].items():
                file = CACHE / f"{i}_{tag}.pt"
                if file.exists():
                    continue
                img = apply(im, p, linear=s["split"] == "train")[0] if p else im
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
                x.clear()
                pred = model(t)[0][0].T
                ids = pred[:, [4, 6]].T.topk(K, dim=1).indices
                scale = torch.cat([torch.full((len(v),), k) for k, v in enumerate(x)])[
                    ids
                ]
                feat = torch.cat(x)[ids]
                feat = torch.cat([feat, torch.ones(2, K, 1)], 2)
                b = pred[ids, :4]
                lo = b[:, :, :2] - b[:, :, 2:] * 0.5
                hi = lo + b[:, :, 2:]
                box = (torch.cat([lo, hi], 2) - torch.tensor([0, 12, 0, 12])) * 2
                box[:, :, ::2].clamp_(0, 1280)
                box[:, :, 1::2].clamp_(0, 720)
                if i == 0:
                    for c in range(2):
                        actual = (
                            (feat[c] * torch.stack(init, 1)[c, scale[c]])
                            .sum(1)
                            .sigmoid()
                        )
                        assert torch.allclose(
                            actual, pred[ids[c], 4 + 2 * c], atol=1e-5
                        )
                torch.save((feat, scale, box), file.with_suffix(".tmp"))
                file.with_suffix(".tmp").replace(file)
            if i % 10 == 0:
                print(i, round(time.time() - start), flush=True)


if __name__ == "__main__":
    extract()
