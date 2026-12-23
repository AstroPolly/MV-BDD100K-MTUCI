"""Run from repository root. Does not change the pilot files."""

from cohort import collect
from features import extract, CACHE
from learn import train
from evaluate import evaluate
from stats import analyze
from secondary import summarize
from checks import verify_full
from paired_examples import examples

if __name__ == "__main__":
    collect()
    for i in range(492):
        for tag in ["clean", "center", "O", "C"]:
            (CACHE / f"{i}_{tag}.pt").unlink(missing_ok=True)
    extract()
    train()
    evaluate()
    analyze()
    summarize()
    verify_full()
    examples()
