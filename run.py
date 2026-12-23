import cv2, torch, json, csv
from ultralytics import YOLO
from prepare import labels, D, R, save
from spots import plan, apply


def run():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    a = labels()
    m = YOLO("yolov8m.pt")
    rows = []
    cohort = []
    masks = R / "masks"
    masks.mkdir(exist_ok=True)
    with (R / "raw.jsonl").open("w") as f:
        for i, row in enumerate(csv.DictReader(open(R / "manifest.csv"))):
            n = row["name"]
            j = int(row["target"])
            b = a[n]
            p = plan(n, b, j)
            full = all(x in p for x in ("center", "edge", "near", "background"))
            pair = "center" in p and "random" in p
            cohort.append(
                dict(**row, map=int(full), pair=int(pair), available=" ".join(p))
            )
            im = cv2.imread(str(D / n))
            assert im.shape == (720, 1280, 3)
            for pos, s in dict(clean=None, **p).items():
                img = im
                if s:
                    img, mask = apply(im, s)
                    file = n[:-4] + "_" + pos + ".png"
                    assert cv2.imwrite(str(masks / file), mask)
                    rows.append(
                        dict(
                            name=n, pos=pos, target=j, profile="cosine", mask=file, **s
                        )
                    )
                res = m.predict(
                    img,
                    device="cpu",
                    imgsz=640,
                    rect=False,
                    conf=0.05,
                    iou=0.70,
                    classes=[0, 2],
                    max_det=300,
                    verbose=False,
                )[0]
                print(
                    json.dumps(
                        dict(
                            name=n,
                            split=row["split"],
                            pos=pos,
                            target=j,
                            gt=b,
                            spot=s,
                            pred=res.boxes.data.tolist(),
                            full=full,
                            pair=pair,
                        )
                    ),
                    file=f,
                    flush=True,
                )
            if i % 8 == 0:
                print(i, flush=True)
    save("masks", rows)
    save("cohort", cohort)


if __name__ == "__main__":
    run()
