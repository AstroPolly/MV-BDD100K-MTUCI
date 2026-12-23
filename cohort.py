from prepare import labels, key, target, D, BASE, V, sha, get, W
from spots import plan
from pathlib import Path
import json, random, requests, concurrent.futures, os

F = Path("full")
F.mkdir(exist_ok=True)
LOCK = Path("full.lock.json")


def choose():
    a = labels()
    pilot = json.loads(Path("images.lock.json").read_text())
    order = sorted((n for n, b in a.items() if any(t[4] == 0 for t in b)), key=key)
    assert order[:128] == list(pilot)
    out = []
    counts = {}
    cursor = 128
    for split, num in [("train", 128), ("cal", 64), ("test", 300)]:
        k = 0
        start = cursor
        four = 0
        while k < num:
            n = order[cursor]
            cursor += 1
            b = a[n]
            j = target(n, b)
            p = plan(n, b, j)
            four += int(len(p) == 5)
            if split == "train":
                rng = random.Random(key(n + "/train"))
                pos = rng.choice(["center", "edge"])
                q = plan(
                    n + "/learn", b, j, rng.uniform(0.25, 1), rng.uniform(0.30, 0.95)
                )
                if pos not in q or "random" not in q:
                    continue
                masks = {"clean": None, "O": q[pos], "C": q["random"]}
            else:
                if "center" not in p:
                    continue
                pos = "center"
                masks = {"center": p[pos]}
                if split == "test":
                    masks["clean"] = None
            out.append(
                dict(
                    name=n,
                    split=split,
                    target=j,
                    gt=b,
                    masks=masks,
                    pos=pos,
                    full=len(p) == 5,
                )
            )
            k += 1
        counts[split] = dict(screened=cursor - start, four=four, included=k)
    (F / "counts.json").write_text(json.dumps(counts, indent=2))
    return out


def collect():
    out = choose()
    if LOCK.exists():
        m = json.loads(LOCK.read_text())
    else:
        paths = (
            json.loads(Path("../paths").read_text())
            if Path("../paths").exists()
            else requests.get(
                "https://huggingface.co/api/datasets/karthik789338/BDD100K-Images/revision/"
                + V,
                timeout=120,
            ).json()
        )
        index = {
            x["rfilename"].split("/")[-1]: x["rfilename"]
            for x in paths["siblings"]
            if "/train/" in x["rfilename"]
        }
        m = {r["name"]: dict(path=index[r["name"]]) for r in out}
    assert list(m) == [r["name"] for r in out]
    (F / "scenes.json").write_text(json.dumps(out))

    def fetch(n):
        q = m[n]
        p = D / n
        tmp = D / (n + ".tmp.jpg")
        if not p.exists():
            if tmp.exists():
                tmp.unlink()
            get(BASE + q["path"], tmp, q.get("sha256"))
            tmp.replace(p)
        q["sha256"] = get("", p, q.get("sha256"))

    with concurrent.futures.ThreadPoolExecutor(14) as pool:
        for i, _ in enumerate(pool.map(fetch, m)):
            if i % 25 == 0:
                print(i, flush=True)
    pilot = json.loads(Path("images.lock.json").read_text())
    assert len({v["sha256"] for v in [*pilot.values(), *m.values()]}) == 620
    LOCK.write_text(json.dumps(m, indent=2))
    get(
        W,
        Path("yolov8m.pt"),
        "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5",
    )


if __name__ == "__main__":
    collect()
