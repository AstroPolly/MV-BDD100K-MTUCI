"""Fine-tune the last YOLOv8m classification convolutions on cached features."""

import csv, json, torch
from pathlib import Path
from torchvision.ops import box_iou
from cohort import F
from features import CACHE

P = json.loads(Path("protocol.json").read_text())
TAGS = ["B", "O", "C"]


def write(name, rows):
    with (F / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(i, tag):
    return torch.load(CACHE / f"{i}_{tag}.pt", weights_only=True)


def train():
    torch.set_num_threads(1)
    scenes = json.loads((F / "scenes.json").read_text())
    init = torch.load(CACHE / "init.pt", weights_only=True)
    features = []
    scales = []
    labels = []
    for i, s in enumerate(scenes):
        if s["split"] != "train":
            continue
        for tag in ["clean", "O", "C"]:
            feat, scale, boxes = read(i, tag)
            features.append(feat)
            scales.append(scale)
            y = torch.zeros_like(scale, dtype=torch.float32)
            for j, c in enumerate([0, 2]):
                gt = [b[:4] for b in s["gt"] if b[4] == c]
                if gt:
                    y[j] = (
                        box_iou(boxes[j], torch.tensor(gt).float()).max(1).values
                        >= P["match"]
                    ).float()
            labels.append(y)
    X, S, Y = map(torch.stack, (features, scales, labels))
    logs = []
    budget = []
    all_w = []
    n = P["sizes"][0]
    bs = P["batch"]
    for seed in P["seeds"]:
        rng = torch.Generator().manual_seed(seed)
        w = torch.nn.Parameter(init.expand(3, -1, -1, -1).clone())
        opt = torch.optim.SGD(
            [w], lr=P["lr"], momentum=P["momentum"], weight_decay=P["weight_decay"]
        )
        for epoch in range(1, P["epochs"] + 1):
            perm = torch.randperm(n, generator=rng)
            active = torch.rand(n, generator=rng) < P["augmentation_probability"]
            loss_sum = torch.zeros(3)
            for start in range(0, n, bs):
                i = perm[start : start + bs]
                ix = 3 * i[None, :] + active[i][None, :] * torch.arange(3)[:, None]
                for j in i.tolist():
                    budget.append(
                        dict(
                            seed=seed,
                            epoch=epoch,
                            name=scenes[j]["name"],
                            active=int(active[j]),
                        )
                    )
                # Group computations by scale, preserving the two class-specific proposal pools.
                x = X[ix]
                s = S[ix]
                y = Y[ix]
                out = (
                    torch.einsum("nbckf,nclf->nbckl", x, w)
                    .gather(-1, s[..., None])
                    .squeeze(-1)
                )
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    out, y, reduction="none"
                )
                loss = bce.sum((1, 2, 3)) / (bs * 16)
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
                loss_sum += loss.detach()
            for j, t in enumerate(TAGS):
                logs.append(
                    dict(
                        seed=seed,
                        variant=t,
                        epoch=epoch,
                        loss=float(loss_sum[j] * bs / n),
                        weight_change=float((w[j].detach() - init).norm()),
                        active=int(active.sum()) if j else 0,
                    )
                )
        assert torch.isfinite(w).all()
        all_w.append(w.detach().clone())
        print("seed", seed, logs[-1], flush=True)
    write("training", logs)
    write("budget", budget)
    torch.save(torch.stack(all_w), F / "heads.pt")


if __name__ == "__main__":
    train()
