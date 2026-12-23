"""Count paired changes where average recall could hide opposite transitions."""

from edge_stats import rows, TAGS, POS, SEEDS
from edge import E, write, selected


def flips():
    a = rows(E / "by_scene.csv")
    ix = {
        (r["variant"], r["name"], int(r["seed"]), r["pos"], r["color"]): int(
            r["target"]
        )
        for r in a
    }
    assert len(ix) == 19440
    out = []
    for t in TAGS:
        for positions, label in [(POS, "all")] + [([z], z) for z in POS]:
            same_success = same_miss = warm = cool = 0
            affected = set()
            for _, s, _ in selected():
                for seed in SEEDS:
                    for pos in positions:
                        key = t, s["name"], seed, pos
                        w = ix[key + ("warm",)]
                        c = ix[key + ("cool",)]
                        if w != c:
                            affected.add(s["name"])
                        same_success += w * c
                        same_miss += (1 - w) * (1 - c)
                        warm += w * (1 - c)
                        cool += c * (1 - w)
            total = same_success + same_miss + warm + cool
            assert total == 5 * 48 * len(positions)
            out.append(
                dict(
                    variant=t,
                    pos=label,
                    pairs=total,
                    both=same_success,
                    neither=same_miss,
                    warm_only=warm,
                    cool_only=cool,
                    flips_pct=100 * (warm + cool) / total,
                    unique_scenes=len(affected),
                )
            )
    write("switches", out)


if __name__ == "__main__":
    flips()
