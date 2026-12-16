import csv
import tempfile
import unittest
from pathlib import Path

from scripts.generate_error_gallery import (
    load_top_confusion_pairs,
    select_representative_errors,
)


class ErrorGalleryPairTests(unittest.TestCase):
    def _write_csv(self, header: list[str], rows: list[dict]) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "errors.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_per_row_error_list_counts_rows(self):
        header = [
            "source_split",
            "source_index",
            "sha256",
            "true_label",
            "predicted_label",
        ]
        counts = {
            ("A", "B"): 2,
            ("C", "D"): 5,
            ("E", "F"): 1,
            ("G", "H"): 3,
            ("A", "C"): 4,
        }
        rows = []
        idx = 0
        for (true_lbl, pred_lbl), n in counts.items():
            for _ in range(n):
                rows.append(
                    {
                        "source_split": "train",
                        "source_index": idx,
                        "sha256": f"sha{idx}",
                        "true_label": true_lbl,
                        "predicted_label": pred_lbl,
                    }
                )
                idx += 1
        path = self._write_csv(header, rows)

        pairs = load_top_confusion_pairs(path, top_k=4)

        self.assertEqual(
            pairs, [("C", "D"), ("A", "C"), ("G", "H"), ("A", "B")]
        )

    def test_aggregated_count_column_is_summed(self):
        header = ["true", "predicted", "count"]
        rows = [
            {"true": "D", "predicted": "E", "count": 2},
            {"true": "F", "predicted": "G", "count": 7},
            {"true": "E", "predicted": "F", "count": 4},
            {"true": "F", "predicted": "G", "count": 1},
        ]
        path = self._write_csv(header, rows)

        pairs = load_top_confusion_pairs(path, top_k=2)

        self.assertEqual(pairs, [("F", "G"), ("E", "F")])

    def test_missing_error_table_returns_empty_list(self):
        self.assertEqual(
            load_top_confusion_pairs(Path("does-not-exist/errors.csv")), []
        )

    def test_selection_uses_top_pairs_and_is_deterministic(self):
        top_pairs = [("A", "B"), ("C", "D"), ("E", "F"), ("G", "H")]
        misclassified = []
        idx = 0
        for true_lbl, pred_lbl in top_pairs:
            for _ in range(3):
                misclassified.append(
                    {
                        "source_split": "test",
                        "source_index": idx,
                        "sha256": f"sha{idx}",
                        "true_label": true_lbl,
                        "predicted_label": pred_lbl,
                    }
                )
                idx += 1
        for true_lbl, pred_lbl in (("A", "C"), ("G", "E")):
            misclassified.append(
                {
                    "source_split": "train",
                    "source_index": idx,
                    "sha256": f"sha{idx}",
                    "true_label": true_lbl,
                    "predicted_label": pred_lbl,
                }
            )
            idx += 1

        first = select_representative_errors(
            misclassified=misclassified,
            top_pairs=top_pairs,
            count=12,
            seed=42,
        )
        second = select_representative_errors(
            misclassified=misclassified,
            top_pairs=top_pairs,
            count=12,
            seed=42,
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first), 12)
        self.assertEqual(len({row["sha256"] for row in first}), 12)
        leading = [
            (row["true_label"], row["predicted_label"]) for row in first[:8]
        ]
        for pair in top_pairs:
            self.assertEqual(leading.count(pair), 2)


if __name__ == "__main__":
    unittest.main()
