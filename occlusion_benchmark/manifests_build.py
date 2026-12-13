# SPDX-License-Identifier: MIT
"""Export scene identities only; deliberately discard local paths and label arrays."""
import argparse
import csv
from pathlib import Path

KEY = ("subject", "action", "subaction", "image_id")
FIELDS = (*KEY, "global_scene_id", "scene_name")


def read(p):
    with p.open(newline="") as f:
        return [{k: r[k] for k in FIELDS} for r in csv.DictReader(f)]


def key(r):
    return tuple(r[k] for k in KEY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exact', 'diagnostic', 'screen', 'confirmation', 'out-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    exact, diagnosis, early, entire = map(read, (args.exact, args.diagnostic, args.screen, args.confirmation))
    hold = [r for r in entire if key(r) not in {key(x) for x in early}]
    assert {key(r) for r in diagnosis} <= {key(r) for r in exact}
    assert {key(r) for r in early} <= {key(r) for r in entire}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for label, rows, n in (("exact_2078", exact, 2078), ("diagnostic_520", diagnosis, 520),
                           ("s8_screen_96", early, 96), ("s8_confirmation_1026", entire, 1026),
                           ("s8_heldout_930", hold, 930)):
        assert len(rows) == len({key(r) for r in rows}) == n
        p = out / f"{label}.csv"
        with p.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
