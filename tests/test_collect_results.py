import unittest

from scripts.collect_results import _determine_status, _schedule_label


class CollectResultsStatusTests(unittest.TestCase):
    def test_partial_record_is_partial_even_without_test_metrics(self):
        run = {"status": "incomplete", "epochs_completed": 2}

        self.assertEqual(_determine_status(run, None), "partial")

    def test_missing_run_or_metrics_is_pending(self):
        self.assertEqual(_determine_status(None, None), "pending")
        self.assertEqual(_determine_status({}, None), "pending")
        self.assertEqual(_determine_status(None, {"test": {}}), "pending")

    def test_dry_run_takes_precedence_over_completion_flags(self):
        run = {
            "max_per_class": 2,
            "run_completed": True,
            "optimizer_schedule_complete": True,
        }

        self.assertEqual(_determine_status(run, {"test": {}}), "dry-run only")

    def test_completed_run_is_complete(self):
        for flag in ("run_completed", "optimizer_schedule_complete", "early_stopped"):
            with self.subTest(flag=flag):
                self.assertEqual(
                    _determine_status({flag: True}, {"test": {}}), "complete"
                )

    def test_run_without_completion_flag_is_not_reported_as_complete(self):
        self.assertEqual(_determine_status({}, {"test": {}}), "pending")


class CollectResultsScheduleTests(unittest.TestCase):
    def test_missing_run_has_no_schedule(self):
        self.assertEqual(_schedule_label(None), "—")
        self.assertEqual(_schedule_label({}), "—")

    def test_early_stop_is_labeled(self):
        run = {"epochs_completed": 17, "total_epochs": 20, "early_stopped": True}

        self.assertEqual(_schedule_label(run), "17/20 (early stop)")

    def test_completed_run_reports_skipped_optimizer_steps(self):
        run = {
            "epochs_completed": 20,
            "total_epochs": 20,
            "early_stopped": True,
            "skipped_optimizer_steps": 2,
        }

        self.assertEqual(_schedule_label(run), "20/20 (2 skipped steps)")

    def test_clean_completed_run_is_marked_complete(self):
        run = {"epochs_completed": 20, "total_epochs": 20, "early_stopped": False}

        self.assertEqual(_schedule_label(run), "20/20 complete")


if __name__ == "__main__":
    unittest.main()
