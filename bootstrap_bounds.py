"""Check a scalar parameter's bootstrap estimates for pile-ups at fit bounds."""

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path


def diagnose(estimates, *, lower=None, upper=None, atol=0.0, threshold=0.5):
    """Summarize one scalar parameter across successful bootstrap fits.

    atol is an absolute tolerance in parameter units. threshold is the fraction
    of estimates at either individual boundary that triggers a warning.
    """
    if lower is None and upper is None:
        raise ValueError("supply a lower bound, an upper bound, or both")
    if any(b is not None and not math.isfinite(b) for b in (lower, upper)):
        raise ValueError("bounds must be finite")
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if lower is not None and upper is not None and lower + atol >= upper - atol:
        raise ValueError("bounds must be ordered with non-overlapping tolerance bands")

    values = list(estimates)
    if len(values) < 2:
        raise ValueError("supply at least two estimates")
    for i, value in enumerate(values, start=1):
        if not math.isfinite(value):
            raise ValueError(f"estimate {i} is nonfinite")
        if ((lower is not None and value < lower - atol) or
                (upper is not None and value > upper + atol)):
            raise ValueError(f"estimate {i} is outside the supplied bounds")

    n = len(values)
    hits = {}
    if lower is not None:
        hits["lower"] = sum(v <= lower + atol for v in values)
    if upper is not None:
        hits["upper"] = sum(v >= upper - atol for v in values)
    flags = [side + "_pileup" for side, count in hits.items() if count / n >= threshold]
    if min(values) == max(values):
        flags.append("constant_estimates")
    return {
        "n": n, "lower": lower, "upper": upper, "atol": atol, "threshold": threshold,
        "mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
        "hits": hits, "flags": flags,
    }


def demo():
    """Fit the same 1,000 resampled datasets with two constraints."""
    observations = [1.8, 1.9, 2.0, 2.0, 2.1, 2.2, 2.3, 2.5]
    rng = random.Random(42)
    # For a constant least-squares fit, the mean minimizes squared loss.
    # With only an upper limit, the constrained solution is min(mean, limit).
    means = [statistics.mean(rng.choices(observations, k=len(observations)))
             for _ in range(1000)]
    return {label: diagnose((min(m, limit) for m in means), upper=limit)
            for label, limit in (("tight", 1.5), ("wide", 3.0))}


def read_estimates(path, column):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or reader.fieldnames.count(column) != 1:
            raise ValueError(f"expected exactly one column named {column!r}")
        for row in reader:
            try:
                yield float(row[column])
            except (TypeError, ValueError):
                raise ValueError(f"invalid {column!r} at CSV line {reader.line_num}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="omit to run the synthetic demo")
    parser.add_argument("--column", help="CSV column of fitted estimates (default: estimate)")
    parser.add_argument("--lower", type=float, help="lower fit bound")
    parser.add_argument("--upper", type=float, help="upper fit bound")
    parser.add_argument("--atol", type=float, help="absolute tolerance (default: 0)")
    parser.add_argument("--threshold", type=float, help="warning fraction (default: 0.5)")
    parser.add_argument("--json", action="store_true", help="write machine-readable results")
    args = parser.parse_args()
    options = {k: getattr(args, k) for k in ("lower", "upper", "atol", "threshold")
               if getattr(args, k) is not None}
    if args.csv is None:
        if options or args.column is not None:
            parser.error("supply a CSV file to use custom bounds or columns")
        results = demo()
    else:
        column = args.column or "estimate"
        try:
            results = {column: diagnose(read_estimates(args.csv, column), **options)}
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(str(exc))
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    for name, result in results.items():
        print(f"{name}: mean {result['mean']:.5g}, sample SD {result['sample_sd']:.5g}")
        for side, hits in result["hits"].items():
            print(f"  {side} bound {result[side]}: {hits}/{result['n']} ({hits/result['n']:.1%})")
        print("  Warnings:", ", ".join(result["flags"]) or "none")


if __name__ == "__main__":
    main()
