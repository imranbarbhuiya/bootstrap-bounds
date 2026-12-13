import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bootstrap_bounds import demo, diagnose, read_estimates

try:
    import numpy as np
except ImportError:
    np = None

HERE = Path(__file__).resolve().parent


class DiagnosticTests(unittest.TestCase):
    def test_paired_demo(self):
        results = demo()
        self.assertEqual(results, demo())
        self.assertEqual(results["tight"]["hits"], {"upper": 1000})
        self.assertEqual(results["tight"]["sample_sd"], 0)
        self.assertEqual(results["tight"]["flags"], ["upper_pileup", "constant_estimates"])
        self.assertEqual(results["wide"]["flags"], [])
        self.assertTrue(0.06 < results["wide"]["sample_sd"] < 0.09)

    def test_only_interior_constant(self):
        r = diagnose([2, 2, 2], lower=1, upper=3)
        self.assertEqual(r["flags"], ["constant_estimates"])

    def test_two_sides_and_threshold(self):
        values = [1, 1, 2, 2]
        r = diagnose(values, lower=1, upper=2)
        self.assertEqual(r["hits"], {"lower": 2, "upper": 2})
        self.assertEqual(r["flags"], ["lower_pileup", "upper_pileup"])
        self.assertAlmostEqual(r["sample_sd"], math.sqrt(1/3))
        self.assertEqual(diagnose(values, lower=1, threshold=0.51)["flags"], [])

    def test_tolerance_and_generator(self):
        values = (v for v in [-1e-8, 0.0001, 0.01, 0.4])
        r = diagnose(values, lower=0, atol=0.0001)
        self.assertEqual(r["hits"]["lower"], 2)
        self.assertEqual(r["flags"], ["lower_pileup"])

    def test_reject_invalid_values(self):
        for values in ([], [0], [0, math.nan], [0, math.inf], [-1, 0], [0, 2]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                diagnose(values, lower=0, upper=1)

    def test_reject_bad_settings(self):
        for options in ({}, dict(lower=2, upper=1), dict(lower=0, upper=1, atol=0.5),
                        dict(lower=math.nan), dict(upper=math.inf), dict(lower=0, atol=-1),
                        dict(lower=0, threshold=0), dict(lower=0, threshold=1.1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                diagnose([0, 1], **options)

    def test_csv_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.csv"
            path.write_text("run,fit\n1,0.3\n2,0.2\n", encoding="utf-8")
            self.assertEqual(list(read_estimates(path, "fit")), [0.3, 0.2])
            for text in ("run\n1\n", "fit,fit\n0,1\n", "run,fit\n1,\n", "fit\nfail\n"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    list(read_estimates(path, "fit"))

    def test_malformed_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.csv"
            for text in ('estimate,run\n0,75,1\n0,64,2\n0,19,3\n',
                         'estimate,run\n0\n', 'estimate,run\n0,"oops\n',
                         'estimate,run,run\n1,2,3\n', 'estimate,\n1,2\n',
                         'estimate\nNaN\n', 'estimate\n1e-400\n', 'estimate\n1e500\n'):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    path.write_text(text, encoding="utf-8")
                    list(read_estimates(path, "estimate"))

    @unittest.skipIf(np is None, "optional NumPy checks")
    def test_numpy_scalars(self):
        for dtype in (np.int32, np.int64, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                result = diagnose(np.array([0, 1, 1], dtype=dtype), lower=dtype(0),
                                  upper=dtype(1), atol=dtype(0), threshold=np.float32(0.5))
                self.assertEqual(result["hits"], {"lower": 1, "upper": 2})
                self.assertEqual(result["flags"], ["upper_pileup"])
                self.assertAlmostEqual(result["sample_sd"], math.sqrt(1/3))
                json.dumps(result, allow_nan=False)

    def test_sd_range(self):
        for scale in (1e-200, 1e160):
            result = diagnose([scale, 2 * scale], lower=0)
            self.assertAlmostEqual(result["sample_sd"] / scale, math.sqrt(0.5))
        with self.assertRaisesRegex(ValueError, "sample SD"):
            diagnose([-1.7e308, 1.7e308], lower=-1.7e308)

    def test_adjacent_integer_bounds(self):
        low = 2 ** 53
        result = diagnose([low, low+1], lower=low, upper=low+1, atol=0.0)
        self.assertEqual(result["hits"], {"lower": 1, "upper": 1})
        self.assertNotIn("constant_estimates", result["flags"])
        with self.assertRaises(ValueError):
            diagnose([low, low+1], lower=low+1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.csv"
            path.write_text(f"estimate\n{low}\n{low+1}\n")
            out = subprocess.check_output([sys.executable, "-B", str(HERE / "bootstrap_bounds.py"),
                                           str(path), "--json", "--upper", str(low+1)])
            self.assertEqual(json.loads(out)["estimate"], diagnose([low, low+1], upper=low+1))

    def test_invalid_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.csv"
            for text, error in [("estimate,run\n0,75,1\n0,64,2\n", "CSV line 2"),
                                ("estimate\n-1.7e308\n1.7e308\n", "sample SD")]:
                path.write_text(text)
                result = subprocess.run([sys.executable, "-B", str(HERE / "bootstrap_bounds.py"),
                                         str(path), "--lower=-1.7e308", "--json"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn(error, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_cli(self):
        cmd = [sys.executable, "-B", str(HERE / "bootstrap_bounds.py")]
        out = subprocess.check_output(cmd + [str(HERE / "example.csv"), "--json",
                                            "--lower", "0", "--atol", "0.0001"])
        self.assertEqual(json.loads(out)["estimate"]["hits"]["lower"], 6)
        wrong = subprocess.run(cmd + ["--upper", "4"], capture_output=True)
        self.assertEqual(wrong.returncode, 2)


if __name__ == "__main__":
    unittest.main()
