"""evaluate_ai.py - runs every real / AI speech clip through Module 2 and
prints the results table (used to fill in the numbers of the report).

Run:  python evaluate_ai.py
"""

import glob
import os

from ai_detector import DEFAULT_MODEL, is_ai

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    print(f"model: {DEFAULT_MODEL}\n")
    header = f"{'clip':16} {'expected':9} {'predicted':10} {'confidence':>10}"
    print(header)
    print("-" * len(header))

    correct = total = 0
    for folder, expected in (("real", "real"), ("ai", "fake")):
        for path in sorted(glob.glob(os.path.join(BASE, "ai_test", folder,
                                                  "*.wav"))):
            res = is_ai(path)
            ok = res["prediction"] == expected
            correct += ok
            total += 1
            print(f"{os.path.basename(path):16} {expected:9} "
                  f"{res['prediction']:10} {res['confidence']:10.4f} "
                  f"{'OK' if ok else 'MISS'}")
    print(f"\ncorrect: {correct}/{total}")


if __name__ == "__main__":
    main()
