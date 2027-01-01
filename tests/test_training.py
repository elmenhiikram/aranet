import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from aranet.checkpoint import restore, save_checkpoint
from aranet.config import Config
from aranet.models import ARANet
from aranet.train import run, train_step, validate

if __package__:
    from .test_training_data import corpus
else:
    from test_training_data import corpus


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = Config(widths=(4, 8), depths=(1, 1), batch_size=2, epochs=2, device="cpu")
        self.model = ARANet(**self.cfg.model_config())
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, 0.9)
        self.batch = (torch.rand(2, 3, 30, 30), torch.rand(2, 1, 30, 30), torch.rand(2, 3, 30, 30))

    def test_defaults_and_invalid_config(self):
        self.assertEqual(Config.load("configs/train.json"), Config())
        self.assertEqual((Config().lr, Config().batch_size), (1e-4, 64))
        for bad in (
            {"seed": -1},
            {"device": "unknown"},
            {"batch_size": 0},
            {"lr": float("nan")},
            {"groups": 3},
            {"lr_decay": 2},
            {"workers": -1},
        ):
            with self.assertRaises(ValueError):
                Config(**bad)

    def test_update_and_validation(self):
        before = next(self.model.parameters()).detach().clone()
        loss = train_step(self.model, self.optimizer, self.batch)
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, next(self.model.parameters())))
        weights = [p.detach().clone() for p in self.model.parameters()]
        self.assertTrue(np.isfinite(validate(self.model, [self.batch], "cpu")))
        self.assertTrue(self.model.training)
        for before, current in zip(weights, self.model.parameters()):
            self.assertTrue(torch.equal(before, current))

    def test_predictions_optimizer_and_rng(self):
        train_step(self.model, self.optimizer, self.batch)
        self.scheduler.step()
        expected = self.model(*self.batch[:2]).detach()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.pt"
            save_checkpoint(
                path,
                self.model,
                self.optimizer,
                self.scheduler,
                epoch=1,
                step=1,
                best=0.1,
                config={},
                manifest_sha256="a",
            )
            draws = (torch.rand(1).item(), random.random(), np.random.rand())
            train_step(self.model, self.optimizer, self.batch)
            with self.assertRaises(ValueError):
                restore(path, self.model, self.optimizer, self.scheduler, {}, "b")
            result = restore(path, self.model, self.optimizer, self.scheduler, {}, "a")
            self.assertEqual(result, (1, 1, 0.1))
            self.assertEqual(draws, (torch.rand(1).item(), random.random(), np.random.rand()))
            self.assertTrue(torch.equal(expected, self.model(*self.batch[:2])))
            self.assertEqual(next(iter(self.optimizer.state.values()))["step"].item(), 1)
            self.assertEqual(self.scheduler.last_epoch, 1)

    def test_resume_and_tensorboard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = corpus(root)
            run(self.cfg, manifest, root / "continuous")
            run(self.cfg, manifest, root / "resumed", until=1)
            run(self.cfg, manifest, root / "resumed", resume=True)
            a, b = [
                torch.load(root / d / "last.pt", weights_only=True)
                for d in ("continuous", "resumed")
            ]
            self.assertEqual(a["step"], 4)
            self.assertEqual(a["best"], b["best"])
            for k, v in a["model_state_dict"].items():
                self.assertTrue(torch.equal(v, b["model_state_dict"][k]))
            events = EventAccumulator(str(root / "resumed/events")).Reload()
            self.assertEqual([e.step for e in events.Scalars("train/l1")], [1, 2, 3, 4])
            self.assertEqual(len(events.Scalars("validation/l1")), 2)
            self.assertTrue((root / "resumed/best.pt").is_file())
