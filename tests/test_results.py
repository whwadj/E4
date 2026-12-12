"""Small CPU regression tests for logging and record-driven plots."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from config import EXPERIMENTS, Run
from dataset import SyntheticImages, data_transforms, make_loader
from trainer import train_run
from visualize import batch_series, epoch_rows, plot_data_scale, plot_generalization, plot_results, plt


class TrainingRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_nonfinite_batch_keeps_previous_updates_and_epoch(self):
        clean, _ = data_transforms()
        data = SyntheticImages(True, clean)
        device = torch.device("cpu")
        original = nn.CrossEntropyLoss
        for value in (math.nan, math.inf):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temp:
                criterion = original()
                calls = 0

                def loss(logits, labels):
                    nonlocal calls
                    calls += 1
                    if calls == 7:  # Epoch 2, batch 2 after one successful update.
                        return logits.new_tensor(value)
                    return criterion(logits, labels)

                args = SimpleNamespace(out=Path(temp), batch_size=10, workers=0,
                                       seed=17, weights_file=None, epochs=3)
                val = make_loader(data, range(20, 30), args, device)
                with patch("trainer.nn.CrossEntropyLoss", return_value=loss):
                    rows, summary = train_run(
                        Run("cnn", "cnn", 2), args, device, data, data, range(20), val,
                        log_batches=True,
                    )
                self.assertEqual(summary["status"], "non_finite")
                self.assertEqual(summary["failed_epoch"], 2)
                self.assertEqual(summary["steps_completed"], 3)
                self.assertEqual([row["steps"] for row in rows], [2])
                folder = args.out / "cnn"
                self.assertTrue((folder / "best.pt").is_file())
                with (folder / "batch_metrics.csv").open(newline="") as handle:
                    records = list(csv.DictReader(handle))
                self.assertEqual([row["global_step"] for row in records], ["1", "2", "3", "3"])
                self.assertEqual([row["updated"] for row in records], ["1", "1", "1", "0"])
                self.assertEqual(records[-1]["batch_loss"], str(value))
                x, raw, ma, invalid = batch_series(folder / "batch_metrics.csv", 2)
                self.assertEqual(x, [1, 2, 3, 3])
                self.assertEqual(invalid, [3])
                self.assertTrue(math.isnan(raw[-1]))
                self.assertAlmostEqual(ma[2], (raw[1] + raw[2]) / 2)


class PlotRecordTests(unittest.TestCase):
    def test_incomplete_legacy_records_render_with_explicit_missing_values(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records, labels = root / "records", {}
            (records / "cnn").mkdir(parents=True)
            (records / "cnn_lr_low").mkdir()
            (records / "config.json").write_text(json.dumps({
                "dataset": "synthetic", "args": {"epochs": 3},
                "experiments": {"4-4": EXPERIMENTS["4-4"]},
            }))
            (records / "summary.json").write_text(json.dumps({
                "cnn": {"best_val_acc": 23, "best_epoch": 1, "last_val_acc": 11, "test_acc": 99},
                "cnn_lr_low": {"status": "failed", "best_val_acc": None},
            }))
            path = records / "cnn" / "metrics.csv"
            path.write_text(
                "epoch,steps,train_acc,val_acc,train_loss,val_loss\n"
                "1,2,18,23,2,1\n"
                "bad,4,80,90,2,1\n"
                "2,4,19,11,inf,\n"
            )
            (records / "cnn_lr_low" / "metrics.csv").touch()
            metrics = epoch_rows(path)
            self.assertEqual([row["epoch"] for row in metrics], [1, 2])
            self.assertTrue(math.isnan(metrics[-1]["train_loss"]))

            def inspect(fig, output):
                labels[output.name] = " ".join(text.get_text() for text in fig.findobj(plt.Text))
                plt.close(fig)

            with patch("visualize.save_figure", side_effect=inspect):
                plot_results(records, root / "out")
            self.assertEqual(set(labels), {"curves_4-4.png", "optimization_4-4.png", "summary_accuracy.png"})
            self.assertIn("Batch Loss log missing", labels["optimization_4-4.png"])
            self.assertIn("23.00% (E1)", labels["summary_accuracy.png"])
            self.assertIn("Incomplete records", labels["summary_accuracy.png"])
            self.assertIn("No valid result · Failed", labels["summary_accuracy.png"])
            self.assertNotIn("99.00%", labels["summary_accuracy.png"])
            self.assertNotIn("11.00%", labels["summary_accuracy.png"])
            self.assertNotIn("CNN (LR = 0.01)", labels["summary_accuracy.png"])

    def test_batch_average_resets_at_gap_and_bad_value(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batch_metrics.csv"
            path.write_text("global_step,batch_loss\n1,4\n2,2\n4,1\n5,NaN\n6,7\n")
            x, raw, avg, invalid = batch_series(path, 3)
        self.assertEqual(x, [1, 2, 3, 4, 5, 6])
        self.assertEqual(invalid, [5])
        self.assertEqual([avg[index] for index in (0, 1, 3, 5)], [4, 3, 1, 7])
        self.assertTrue(math.isnan(raw[2]))
        self.assertTrue(math.isnan(avg[4]))

    def test_data_scale_uses_real_counts_and_a_shared_epoch(self):
        names = EXPERIMENTS["4-6"]
        counts = [70, 150, 500]
        histories = {
            name: [dict(epoch=1, train_acc=20 + index, val_acc=22, steps=index + 1)]
            for index, name in enumerate(names)
        }
        histories["cnn"].append(dict(epoch=2, train_acc=95, val_acc=75, steps=6))
        results = {name: {"n_train": count} for name, count in zip(names, counts)}

        def inspect(fig, _):
            accuracy, gaps = fig.axes
            self.assertEqual(list(accuracy.lines[0].get_xdata()), counts)
            self.assertEqual(list(accuracy.lines[0].get_ydata()), [20, 21, 22])
            self.assertEqual([bar.get_height() for bar in gaps.patches], [-2, -1, 0])
            footer = fig.legends[0].get_title().get_text()
            self.assertIn("Common epoch 1", footer)
            self.assertIn("500: 3 updates", footer)
            plt.close(fig)

        with patch("visualize.save_figure", side_effect=inspect):
            plot_data_scale(names, histories, results, Path("."), "Synthetic smoke test")

    def test_generalization_warns_when_final_epochs_differ(self):
        names = EXPERIMENTS["4-5"]
        histories = {
            "cnn": [dict(epoch=1, train_acc=20, val_acc=22),
                    dict(epoch=2, train_acc=40, val_acc=36)],
            "cnn_aug": [dict(epoch=1, train_acc=18, val_acc=23)],
        }
        results = {"cnn": {}, "cnn_aug": {"status": "interrupted", "failed_epoch": 2}}

        def inspect(fig, _):
            gaps, accuracy = fig.axes
            self.assertEqual(list(gaps.lines[-1].get_ydata()), [-5])
            self.assertEqual([bar.get_height() for bar in accuracy.patches], [40, 36, 18, 23])
            self.assertIn("Final recorded epochs differ", fig.legends[0].get_title().get_text())
            plt.close(fig)

        with patch("visualize.save_figure", side_effect=inspect):
            plot_generalization(names, histories, results, Path("."), "Synthetic smoke test")


if __name__ == "__main__":
    unittest.main()
