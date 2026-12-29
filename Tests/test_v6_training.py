"""Stage 01 uses the full, unscaled training path and its public loss."""
import unittest
from pathlib import Path

import torch

from Src.config import ExperimentConfig
from Src.objectives import neurosonic_loss

ROOT = Path(__file__).resolve().parents[1]


class TrainingPath(unittest.TestCase):
    def test_v6_isolated_full_schedule(self):
        from Scripts.run_v6 import load_config
        c = load_config()
        base = ExperimentConfig.load(ROOT / "Configs/cinebrain_full.json")
        self.assertEqual(c.dataset, base.dataset)
        self.assertEqual(c.model, base.model)
        self.assertEqual(c.inference, base.inference)
        self.assertEqual(c.output_dir, ROOT / "outputs/cinebrain_v6")
        self.assertEqual(ROOT / c.training.checkpoint_dir, c.output_dir / "checkpoints")
        self.assertEqual((c.training.epochs, c.training.batch_size), (400, 32))
        self.assertEqual((c.inference.solver, c.inference.num_steps), ("heun", 100))

    def test_eq3_and_target_velocity(self):
        x = torch.tensor([[2., -4.], [3., 7.]])
        noise = torch.tensor([[0., 4.], [-1., 3.]])
        t = torch.tensor([.25, .75])
        loss, d = neurosonic_loss(lambda z, t, e: x, x[:, None], x, noise, t,
                                  return_details=True)
        torch.testing.assert_close(d["zt"], torch.tensor([[.5, 2.], [2., 6.]]))
        torch.testing.assert_close(d["v_target"], x - noise)
        torch.testing.assert_close(d["v_target"], (x - d["zt"]) / (1 - t[:, None]))
        self.assertEqual(loss.item(), 0.)

    def test_unit_gaussian_and_time_support(self):
        torch.manual_seed(17)
        x = torch.zeros(4096, 32)
        _, d = neurosonic_loss(lambda z, t, e: x, x[:, None], x, return_details=True)
        self.assertLess(abs(d["noise"].mean().item()), .01)
        self.assertLess(abs(d["noise"].std().item() - 1.), .01)
        self.assertTrue(((d["t"] >= 0) & (d["t"] < .999)).all())

    def test_interior_l1_including_final_float32_time(self):
        x = torch.zeros(2, 3)
        t = torch.tensor([.5, .99])
        eeg = torch.ones(2, 1, 3, requires_grad=True)
        loss = neurosonic_loss(lambda z, t, e: e[:, 0], eeg, x, x, t)
        self.assertAlmostEqual(loss.item(), 153., places=3)
        loss.backward()
        torch.testing.assert_close(eeg.grad[1], torch.full((1, 3), 50.))
        last = torch.nextafter(torch.ones(2), torch.zeros(2))
        loss = neurosonic_loss(lambda z, t, e: e[:, 0], eeg, x, x, last)
        self.assertEqual(loss.item(), 3 * 2**24)

    def test_invalid_time_rejected_before_velocity_division(self):
        x = torch.ones(1, 4)
        for t in (1., 1.01, -.01, float("nan")):
            with self.assertRaises(ValueError):
                neurosonic_loss(lambda z, t, e: x, x[:, None], x, x, torch.tensor([t]))

    def test_v6_denies_prior_outputs_and_dataset_drift(self):
        import json
        import tempfile
        from Scripts.run_v6 import CONFIG, load_config

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial.json"
            for key, value in (("experiment_name", "cinebrain_v5"),
                               ("output_root", "outputs/cinebrain_v4"),
                               ("train_subjects", [1, 2, 3, 5])):
                raw = json.loads(CONFIG.read_text())
                if key == "train_subjects":
                    raw["dataset"].update(train_subjects=value, val_subjects=[4])
                else:
                    raw[key] = value
                path.write_text(json.dumps(raw))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_synthetic_cpu_fit_ema_checkpoint_and_generation(self):
        import tempfile
        from Scripts.run_v6 import load_config, train
        from Scripts.run_evaluation import load_model
        from Src.evaluate import evaluate_model

        torch.manual_seed(42)
        c = load_config()
        with tempfile.TemporaryDirectory() as folder:
            c.output_root = folder
            c.model.hidden_dim, c.model.num_heads, c.model.num_blocks = 16, 2, 1
            c.model.dropout_start = c.model.dropout_end = 0
            c.training.epochs, c.training.num_workers = 1, 0
            c.training.batch_size = c.training.micro_batch_size = 2
            c.training.precision = "fp32"
            data = torch.utils.data.TensorDataset(torch.randn(4, 64, 4000),
                                                  torch.randn(4, 64000))
            validation = torch.utils.data.TensorDataset(torch.randn(2, 64, 4000),
                                                        torch.randn(2, 64000))
            train(c, data, validation, torch.device("cpu"))
            model, epoch = load_model(c, c.output_dir / "checkpoints/best.pt")
            self.assertEqual(epoch, 1)
            result = evaluate_model(model, validation, device="cpu", num_steps=100)
            self.assertEqual(result["generated_audio"].shape, (2, 64000))
            self.assertTrue(result["generated_audio"].isfinite().all())
            with self.assertRaises(FileExistsError):
                train(c, data, validation, torch.device("cpu"))
