import json, pathlib, unittest
ROOT = pathlib.Path(__file__).resolve().parents[1]
class TestOutputs(unittest.TestCase):
    def test_summary(self):
        s = json.loads((ROOT/"outputs/summary.json").read_text())
        self.assertEqual(s["cleaning"]["raw_rows"], 7043)
        for m in s["models"].values():
            lo, hi = m["roc_auc_ci95_bootstrap"]
            self.assertLess(lo, m["test_at_0.5"]["roc_auc"]); self.assertGreater(hi, m["test_at_0.5"]["roc_auc"])
if __name__ == "__main__":
    unittest.main()
