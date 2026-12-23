import csv, json, math
from prepare import R, sha
from score import match, iou, link


def read(k):
    return list(csv.DictReader((R / (k + ".csv")).open()))


def verify():
    data = [json.loads(x) for x in (R / "raw.jsonl").read_text().splitlines()]
    cohort = read("cohort")
    assert len(cohort) == 128 == len(set(r["name"] for r in cohort))
    assert len({x["sha256"] for x in read("manifest")}) == 128
    assert (
        len(data)
        == 128 + len(read("masks"))
        == len(set((x["name"], x["pos"]) for x in data))
    )
    from spots import apply, valid, plan
    import numpy as np, cv2

    blank = np.zeros((720, 1280, 3), np.uint8)
    for x in data:
        p = x["spot"]
        j = x["target"]
        b = x["gt"]
        n = x["name"]
        if p:
            assert valid(p["x"], p["y"], p["r"], b[:j] + b[j + 1 :])
            _, mask = apply(blank, p)
            assert np.array_equal(
                mask,
                cv2.imread(str(R / "masks" / (n[:-4] + "_" + x["pos"] + ".png")), 0),
            )
        else:
            assert set(plan(n, b, j)) == {
                z["pos"] for z in data if z["name"] == n and z["spot"]
            }
    for m in read("metrics"):
        x = next(x for x in data if x["name"] == m["name"] and x["pos"] == m["pos"])
        c = int(m["cls"])
        assert int(m["TP"]) + int(m["FN"]) == sum(g[4] == c for g in x["gt"])
        assert int(m["TP"]) + int(m["FP"]) == sum(
            p[5] == c and p[4] >= 0.25 for p in x["pred"]
        )
    schedule = read("schedule")
    assert len(schedule) == 3 * 30 * 64 * 2
    for a, b in zip(schedule[::2], schedule[1::2]):
        assert all(
            a[k] == b[k]
            for k in (
                "seed",
                "epoch",
                "name",
                "target",
                "requested",
                "active",
                "I",
                "A",
                "r",
                "pixels",
            )
        )
    assert (
        match([[0, 0, 10, 10, 0.8, 0]] * 2, [[0, 0, 10, 10, 0]], 0)[0][1]["hit"] == None
    )
    from design import components

    assert components([[1, 1, 1], [0, 0, 0]]) == (0.5, 0, 0)
    assert components([[0, 1, -1], [0, 1, -1]]) == (0, 1, 0)
    print(
        "OK:",
        len(cohort),
        "scenes,",
        len(data),
        "inputs,",
        len(schedule) // 2,
        "paired training slots",
    )


if __name__ == "__main__":
    verify()
