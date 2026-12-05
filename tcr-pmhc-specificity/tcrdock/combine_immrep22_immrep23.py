#!/usr/bin/env python3
"""
Combine the IMMREP22 and IMMREP23 *test* sets (not their training splits) into
one TCRdock-ready TSV -- each is a real, held-out labeled evaluation set from
its respective challenge, and each lands close to ~3K rows on its own:
  IMMREP22 true_set/testSet_Global.txt: 619 rows (ground-truth epitope only,
    no negatives -- ok as a modeling target, but there's no non-binder call)
  IMMREP23 solutions.csv:               3484 rows (598 binders / 2886 non-binders)

usage: python combine_immrep22_immrep23.py
inputs (expected in dt/):
  IMMREP22/true_set/testSet_Global.txt
  IMMREP23/data/solutions.csv
output:
  dt/combined_immrep22_immrep23.tsv
"""
from combine_immrep_tcrvdb import DT, build_and_write, load_immrep22_test, load_immrep23_test


def main():
    df22 = load_immrep22_test()
    df23 = load_immrep23_test()
    build_and_write([df22, df23], DT / "combined_immrep22_immrep23.tsv")


if __name__ == "__main__":
    main()
