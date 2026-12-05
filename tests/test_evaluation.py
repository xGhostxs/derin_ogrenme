import unittest

from src.evaluate import compare_predictions, compute_metrics


class EvaluationTests(unittest.TestCase):
    def test_metrics_keep_all_configured_classes(self):
        metrics = compute_metrics(
            [0, 0, 1, 1],
            [0, 1, 1, 1],
            ["class_a", "class_b", "class_c"],
        )

        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(len(metrics["confusion_matrix"]), 3)
        self.assertIn("class_c", metrics["class_report"])

    def test_comparison_uses_paired_predictions_and_reproducible_bootstrap(self):
        first = compare_predictions(
            [0, 0, 1, 1],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            ["class_a", "class_b"],
            bootstrap_samples=50,
            seed=7,
        )
        second = compare_predictions(
            [0, 0, 1, 1],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            ["class_a", "class_b"],
            bootstrap_samples=50,
            seed=7,
        )

        self.assertEqual(first["mcnemar_table"], [[2, 0], [2, 0]])
        self.assertEqual(first["macro_f1_difference_95ci"], second["macro_f1_difference_95ci"])
        self.assertEqual(first["sample_count"], 4)

    def test_comparison_rejects_misaligned_predictions(self):
        with self.assertRaises(ValueError):
            compare_predictions([0, 1], [0], [1, 1], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
