from sensitivity import check
from prepare import prepare
from run import run
from score import summarize
from examples import draw
from design import schedules
from verify import verify

if __name__ == "__main__":
    prepare()
    run()
    summarize()
    check()
    draw()
    schedules()
    verify()
