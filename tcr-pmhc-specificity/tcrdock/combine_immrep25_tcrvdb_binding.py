#!/usr/bin/env python3
"""
A smaller, higher-confidence alternative to combined_immrep23_immrep25_tcrvdb.tsv:
IMMREP25 (real binder/non-binder challenge labels, 10000 rows) plus only the
TCRvdb rows that have an actual functional binding call -- the YLQ/GLC screen
(636 rows) -- rather than the full TCRvdb export. IMMREP23 is left out
entirely: its train split (VDJdb_paired_chain.csv) is positives-only, and
mixing it in was most of what made the full combined dataset large without
adding real negative-binding evidence.

usage: python combine_immrep25_tcrvdb_binding.py
output: dt/combined_immrep25_tcrvdb_binding.tsv
"""
from combine_immrep_tcrvdb import DT, build_and_write, load_adaptive_lookup, load_immrep25, load_tcrvdb


def main():
    lookup = load_adaptive_lookup()

    dfvdb = load_tcrvdb()
    dfvdb = dfvdb[dfvdb['has_binding_data']].copy()
    print(f"tcrvdb: keeping {len(dfvdb)} rows with real binding calls (YLQ/GLC screen)")

    df25 = load_immrep25(lookup)

    build_and_write([dfvdb, df25], DT / "combined_immrep25_tcrvdb_binding.tsv")


if __name__ == "__main__":
    main()
