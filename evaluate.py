"""evaluate.py - runs every test query against the reference database and
prints a report table (used to fill in the numbers of the written report).

Run:  python evaluate.py [--threshold 0.75]
"""

import argparse
import json
import os

from fingerprint import analyze_query, build_database

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.75)
    args = ap.parse_args()

    db_dir = os.path.join(BASE, "database", "audio")
    qry_dir = os.path.join(BASE, "test_queries")
    with open(os.path.join(qry_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)

    print(f"building fingerprints for {db_dir} ...")
    db = build_database(db_dir)
    print(f"  {len(db)} reference clips, "
          f"{sum(len(c.windows) for c in db)} windows\n")

    header = f"{'query':24} {'expected':22} {'best match':22} {'score':>7} {'flag':>5}"
    print(header)
    print("-" * len(header))

    hits = 0
    for name in sorted(manifest):
        info = manifest[name]
        res = analyze_query(os.path.join(qry_dir, name), db, args.threshold)
        expected = info["source"] or "-- none --"
        ok = (res.best_match == expected) if expected != "-- none --" \
            else (not any(s.flagged for s in res.segments))
        hits += ok
        flag = "YES" if any(s.flagged for s in res.segments) else "no"
        print(f"{name:24} {expected:22} {res.best_match:22} "
              f"{res.best_score:7.3f} {flag:>5}")

        for s in res.segments:
            mark = "*" if s.flagged else " "
            print(f"    seg{s.index} {s.start:4.1f}-{s.end:4.1f}s "
                  f"-> {s.match:22} {s.score:6.3f} {mark}")
        print(f"    coverage = {res.coverage * 100:.1f} %")
        print()

    print(f"correct matches: {hits}/{len(manifest)} "
          f"at threshold {args.threshold:.2f}")


if __name__ == "__main__":
    main()
