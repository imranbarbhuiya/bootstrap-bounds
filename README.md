# Bootstrap bounds

A thousand fits return exactly 1.5. How precise is the estimate?

In this example every observation is above 1.5, and the fitting routine
cannot return a larger value. The upper limit forces every bootstrap
estimate to agree. The sample standard deviation is zero even though
the observations vary.

## Reproduce the example

Use Python 3.9 or later. No additional packages, data or network access
are required. All examples use synthetic values.

```sh
python3 bootstrap_bounds.py
python3 -m unittest -v
```

The demo resamples eight observations with replacement 1,000 times using
seed 42. Each resample is used twice. The model fits a constant by least
squares, so its constrained solution is the smaller of the sample mean
and the upper bound.

| Upper bound | Fits at the bound | SD of fitted values |
| ---: | ---: | ---: |
| 1.5 | 1,000 / 1,000 | 0 |
| 3.0 | 0 / 1,000 | about 0.073 |

The wider bound is a control in this simulation. In a real model a limit
may have a physical meaning. Keep valid constraints in place.

## Check your own estimates

Use one row per successful resample and one column per parameter.
Run the check separately for each parameter, supplying the limits actually
used in the fit. The included CSV has ten example estimates, five exactly
at zero and one near zero.

```sh
python3 bootstrap_bounds.py example.csv --lower 0 --atol 0.0001
python3 bootstrap_bounds.py example.csv --column estimate --lower 0 --threshold 0.8 --json
```

The first command counts six of ten values at the lower bound. The second
uses exact equality and a higher warning threshold, so it reports five
hits and no warning. The same check is available from Python.

```python
from bootstrap_bounds import diagnose

result = diagnose([0.0, 0.0, 0.02, 0.09], lower=0)
print(result["hits"])   # {'lower': 2}
print(result["flags"])  # ['lower_pileup']
```

- Use a comma-separated file with unique, nonempty column names and the
  same number of fields in every row. Use a decimal point for fractions.
  Integer inputs keep their exact values for boundary comparisons. Other
  values use Python floating-point precision. The Python API accepts
  one-dimensional NumPy integer and floating-point arrays.
- Supply at least two finite estimates and at least one finite bound.
  The absolute tolerance is in parameter units and defaults to zero.
  Choose it using the numerical precision of the fit. Values outside the
  range by more than that tolerance cause an error.
- Lower and upper hits are counted separately. Each side triggers a
  warning at or above the chosen fraction (default 0.5). This is an
  adjustable screening rule with no statistical significance attached.
  Identical values also trigger `constant_estimates`, even in the interior.
- The reported SD uses the sample denominator n − 1. Warnings are data
  in the output. Invalid input exits with status 2. If an input or the
  sample SD falls outside floating-point range, rescale the estimates,
  bounds and tolerance together. Run with `--help` for the command options.

## Interpreting a warning

Check failed fits separately and record how many there were. Examine the
objective near the bound, the optimizer's convergence status and the precision
of saved values. A real boundary, rounding or a flat objective can all produce
repeated estimates. A pile-up alone cannot identify the cause, and a clean
report cannot establish that an uncertainty interval is reliable.

[MIT license](LICENSE)
