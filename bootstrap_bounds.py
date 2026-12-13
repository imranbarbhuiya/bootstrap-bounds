"""Check a scalar parameter's bootstrap estimates for pile-ups at fit bounds."""

import argparse
import csv
import json
import math
import random
import statistics
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from numbers import Integral, Real
from pathlib import Path


def number(value):
    """Convert real scalars to JSON-safe Python numbers without rounding integers."""
    if not isinstance(value, Real):
        raise ValueError("expected a real number")
    try:
        result = int(value) if isinstance(value, Integral) else float(value)
        if math.isfinite(result) and (result != 0 or value == 0):
            return result
    except OverflowError:
        pass
    raise ValueError("expected a finite number in floating-point range")


def parse_number(text):
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise ValueError("expected a number") from None
    if not value.is_finite() or (value and value.adjusted() > 308):
        raise ValueError("expected a finite number in floating-point range")
    if value == value.to_integral_value():
        return number(int(value))
    result = number(float(value))
    if result == 0:
        raise ValueError("number too small to represent")
    return result


def sample_sd(values):
    # Squaring even representable deviations can underflow or overflow.
    # Keep the variance exact until the square root, including on Python 3.9.
    variance = statistics.variance(Fraction(v) for v in values)
    with localcontext() as context:
        context.prec = 40
        sd = float((Decimal(variance.numerator) / Decimal(variance.denominator)).sqrt())
    if not math.isfinite(sd) or (sd == 0 and variance):
        raise ValueError("sample SD outside floating-point range, rescale the estimates")
    return sd


def diagnose(estimates, *, lower=None, upper=None, atol=0.0, threshold=0.5):
    """Summarize one scalar parameter across successful bootstrap fits.

    atol is an absolute tolerance in parameter units. threshold is the fraction
    of estimates at either individual boundary that triggers a warning.
    """
    if lower is None and upper is None:
        raise ValueError("supply a lower bound, an upper bound, or both")
    lower = None if lower is None else number(lower)
    upper = None if upper is None else number(upper)
    atol, threshold = number(atol), number(threshold)
    if atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")

    # Adding even 0.0 to a large integer can change which values count as hits.
    tolerance = Fraction(atol)
    if lower is not None:
        low_start, low_end = Fraction(lower) - tolerance, Fraction(lower) + tolerance
    if upper is not None:
        high_start, high_end = Fraction(upper) - tolerance, Fraction(upper) + tolerance
    if lower is not None and upper is not None and low_end >= high_start:
        raise ValueError("bounds must be ordered with non-overlapping tolerance bands")

    values = []
    for i, raw in enumerate(estimates, start=1):
        try:
            value = number(raw)
        except ValueError as exc:
            raise ValueError(f"estimate {i}: {exc}") from None
        if ((lower is not None and value < low_start) or
                (upper is not None and value > high_end)):
            raise ValueError(f"estimate {i} is outside the supplied bounds")
        values.append(value)

    n = len(values)
    if n < 2:
        raise ValueError("supply at least two estimates")
    hits = {}
    if lower is not None:
        hits["lower"] = sum(v <= low_end for v in values)
    if upper is not None:
        hits["upper"] = sum(v >= high_start for v in values)
    flags = [side + "_pileup" for side, count in hits.items() if count / n >= threshold]
    if min(values) == max(values):
        flags.append("constant_estimates")
    return {
        "n": n, "lower": lower, "upper": upper, "atol": atol, "threshold": threshold,
        "mean": statistics.mean(values), "sample_sd": sample_sd(values),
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
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            if any(not name.strip() for name in header) or len(set(header)) != len(header):
                raise ValueError("CSV header names must be nonempty and unique")
            if column not in header:
                raise ValueError(f"expected a column named {column!r}")
            index = header.index(column)
            for cells in reader:
                if len(cells) != len(header):
                    raise ValueError(f"expected {len(header)} fields at CSV line {reader.line_num}")
                try:
                    yield parse_number(cells[index])
                except ValueError as exc:
                    raise ValueError(f"invalid {column!r} at CSV line {reader.line_num}: {exc}") from None
        except csv.Error as exc:
            raise ValueError(f"invalid CSV at line {reader.line_num}: {exc}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="omit to run the synthetic demo")
    parser.add_argument("--column", help="CSV column of fitted estimates (default: estimate)")
    parser.add_argument("--lower", type=parse_number, help="lower fit bound")
    parser.add_argument("--upper", type=parse_number, help="upper fit bound")
    parser.add_argument("--atol", type=parse_number, help="absolute tolerance (default: 0)")
    parser.add_argument("--threshold", type=parse_number, help="warning fraction (default: 0.5)")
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
