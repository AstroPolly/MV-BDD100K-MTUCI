"""Fixed pilot cohort. No validation/test images from the official val split."""

from pathlib import Path
import csv, hashlib, json, zipfile, requests, time
from concurrent.futures import ThreadPoolExecutor

D = Path("data")
R = Path("results")
L = "https://huggingface.co/datasets/yiyi159/bdd100k-train/resolve/93a4679b25e6c29252404353927aee58b62a8c5f/faster-rcnn-lighting.zip"
V = "8f6ba5d675567ca3a98c50947bdd83524c4749f8"
BASE = "https://huggingface.co/datasets/karthik789338/BDD100K-Images/resolve/" + V + "/"
W = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def key(x):
    return sha(("BDD26/" + x).encode())


def save(name, rows):
    R.mkdir(exist_ok=True)
    with (R / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def get(url, p, expected=None):
    for i in range(5):
        try:
            if not p.exists():
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                if p.suffix == ".jpg" and not r.content.startswith(b"\xff\xd8"):
                    raise ValueError(url)
                p.write_bytes(r.content)
            h = sha(p.read_bytes())
            if expected and h != expected:
                raise ValueError("Checksum mismatch " + str(p))
            return h
        except requests.RequestException:
            if i == 4:
                raise
            time.sleep(2**i)


def labels():
    D.mkdir(exist_ok=True)
    get(
        L,
        D / "labels.zip",
        "8563f91b53287e419d4eb92a99e6099453b97e666449f4c76dfb43e562156621",
    )
    with zipfile.ZipFile(D / "labels.zip") as z:
        lines = (
            z.read("faster-rcnn-lighting/bdd_daytime_train.txt").decode().splitlines()
        )
    out = {}
    for line in lines:
        name, *boxes = line.split()
        name = name.split("/")[-1]
        out[name] = [
            b
            for b in [list(map(int, x.split(","))) for x in boxes]
            if b[2] > b[0] and b[3] > b[1]
        ]
    assert len(out) == 36728
    return out


def target(n, b):
    return min(
        (i for i, x in enumerate(b) if x[4] == 0), key=lambda i: key(n + "/" + str(i))
    )


def prepare():
    a = labels()
    names = sorted((n for n, b in a.items() if any(x[4] == 0 for x in b)), key=key)
    print("pedestrian scenes", len(names), flush=True)
    lock = Path("images.lock.json")
    if lock.exists():
        m = json.loads(lock.read_text())
    else:
        r = requests.get(
            "https://huggingface.co/api/datasets/karthik789338/BDD100K-Images/revision/"
            + V,
            timeout=120,
        )
        r.raise_for_status()
        paths = {
            x["rfilename"].split("/")[-1]: x["rfilename"]
            for x in r.json()["siblings"]
            if "/train/" in x["rfilename"]
        }
        m = {n: dict(path=paths[n]) for n in names[:128]}
    assert list(m) == names[:128]

    def fetch(n):
        m[n]["sha256"] = get(BASE + m[n]["path"], D / n, m[n].get("sha256"))

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, m))
    assert len({x["sha256"] for x in m.values()}) == 128
    lock.write_text(json.dumps(m, indent=2))
    save(
        "manifest",
        [
            dict(
                name=n,
                split="train" if i < 64 else "validation",
                target=target(n, a[n]),
                ped=sum(b[4] == 0 for b in a[n]),
                car=sum(b[4] == 2 for b in a[n]),
                **m[n]
            )
            for i, n in enumerate(m)
        ],
    )
    get(
        W,
        Path("yolov8m.pt"),
        "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5",
    )


if __name__ == "__main__":
    prepare()
