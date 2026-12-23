"""Replay white centers via follow-up pipeline and compare with original endpoint."""

import csv, json
from pathlib import Path
import numpy as np
import edge


def control():
    original = edge.selected
    dest = edge.E / "white_replay"
    dest.mkdir(exist_ok=True)
    prior = edge.colors, edge.E
    try:
        edge.E = dest
        edge.colors = {"white": np.array([255.0, 255.0, 255.0])}
        edge.selected = lambda: [
            (i, s, {"center": ps["center"]}) for i, s, ps in original()
        ]
        edge.run()
    finally:
        edge.colors, edge.E = prior
        edge.selected = original
    ref = {
        (r["name"], int(r["seed"]), r["variant"]): [
            int(r[k]) for k in ("target", "TP", "FP")
        ]
        for r in csv.DictReader(open("full/by_scene.csv"))
        if r["condition"] == "center" and r["cls"] == "0"
    }
    scores = []
    scenes = json.loads(Path("full/scenes.json").read_text())
    for line in (dest / "predictions.jsonl").read_text().splitlines():
        i, k, c, seed, v, records = json.loads(line)
        s = scenes[i]
        found = [h for b, h in records if h is not None]
        calc = [int(s["target"] in found), len(found), len(records) - len(found)]
        scores.append(
            dict(
                name=s["name"],
                seed=seed,
                variant=v,
                same=int(calc == ref[s["name"], seed, v]),
            )
        )
    edge.write("white_check", scores)
    print(sum(x["same"] for x in scores), "/", len(scores))


if __name__ == "__main__":
    control()
