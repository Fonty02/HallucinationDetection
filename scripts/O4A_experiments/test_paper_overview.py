import unittest

import pandas as pd

from paper_overview import independent_costs
from plot_paper_results import METHODS, macro_stats, paper_panel


class PaperOverviewTests(unittest.TestCase):
    def test_equal_weight_per_configuration(self):
        rows = [dict(family="cross_llm", trainer="A", tester="B", train_dataset="F",
                     eval_dataset="F", role="tester", method=m, layer_type=layer,
                     seed=seed, score=score)
                for m in METHODS
                for layer, seed, score in (("x", 1, .2), ("x", 2, .4), ("y", 1, .9), ("y", 2, .9))]
        rows[3]["score"] = float("nan")
        panel, info = paper_panel(pd.DataFrame(rows), "cross_llm")
        self.assertEqual(info["common_configs"], 2)
        stats = macro_stats(panel)
        for value in stats["mean"]:
            self.assertAlmostEqual(value, .6)
        self.assertTrue(pd.isna(stats.loc[METHODS[0], "std"]))
        self.assertAlmostEqual(stats.loc[METHODS[1], "std"], .05 * 2**.5)

    def test_local_fit_uses_only_reciprocal_detector_costs(self):
        fits = pd.DataFrame([
            dict(family="cross_llm", method="ridge_regressor", role="trainer",
                 trainer=a, tester=b, train_dataset="F", layer_type="x", seed=1,
                 detector_time_s=t, detector_params=10, aligner_time_s=1000)
            for a, b, t in [("A", "B", 3), ("B", "A", 5)]])
        costs = independent_costs(fits)
        self.assertEqual(costs.total_train_time_s.tolist(), [8, 8])
        self.assertEqual(costs.total_params.tolist(), [20, 20])
        with self.assertRaises(ValueError):
            independent_costs(fits.iloc[:1])


if __name__ == "__main__":
    unittest.main()
