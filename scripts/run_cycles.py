"""Run the 768 cycle conditions of one material and write a CSV file."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dacmix import MATERIALS
from dacmix.cycle import Cycle, conditions
from dacmix.models import PRESENT


def run(material, model, description, group):
    cycle = Cycle(material, model, description)
    return [{"cycle": i, **cycle.run(*c)} for i, c in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=MATERIALS)
    parser.add_argument("--model", default="selected")
    parser.add_argument("--description", default="five gases", choices=PRESENT)
    parser.add_argument("--every", type=int, default=1, help="run every n-th condition only")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    todo = list(enumerate(conditions()))[:: args.every]
    groups = [todo[k :: 4 * args.jobs] for k in range(4 * args.jobs)]
    job = partial(run, args.material, args.model, args.description)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for part in pool.map(job, groups) for row in part]
    table = pd.DataFrame(rows).sort_values("cycle")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, lineterminator="\n")
    print(f"{len(table)} cycles, {int((~table.solved).sum())} not solved")


if __name__ == "__main__":
    main()
