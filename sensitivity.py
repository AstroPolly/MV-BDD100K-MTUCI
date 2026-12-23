"""Check whether working-threshold phantoms had low-confidence predecessors."""

import json
from score import audit, link, match
from prepare import R, save


def check():
    rows = []
    for line in (R / "raw.jsonl").read_text().splitlines():
        d = json.loads(line)
        if not d["spot"]:
            base = d
            continue
        for c in [0, 2]:
            old = match(base["pred"], base["gt"], c, 0.05)[0]
            for e in audit(d, base, c)[1]:
                if e["event"] != "phantom":
                    continue
                z, k = link([e[q] for q in ["x1", "y1", "x2", "y2"]], old)
                rows.append(
                    dict(
                        name=d["name"],
                        split=d["split"],
                        pos=d["pos"],
                        cls=c,
                        map=int(d["full"]),
                        confidence=e["score"],
                        link_005=z,
                        previous_score=old[k]["box"][4] if z else "",
                        stable=int(z < 0.30),
                    )
                )
    if rows:
        save("sensitivity", rows)
    else:
        (R / "sensitivity.csv").write_text(
            "name,split,pos,cls,map,confidence,link_005,previous_score,stable\n"
        )


if __name__ == "__main__":
    check()
