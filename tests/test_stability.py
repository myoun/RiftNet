import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from riftnet import fileio
from riftnet.adapter import CRAFT_CANCEL, CRAFT_OFFSET, REROLL_RIFTS, SHOP_DONE, SHOP_OFFSET
from riftnet.fileio import atomic_torch_save
from riftnet.ppo import _with_craft_actions


class CraftMaskTests(unittest.TestCase):
    def test_reroll_is_not_a_craft_action(self):
        actions = torch.tensor([0, SHOP_OFFSET, CRAFT_OFFSET, CRAFT_OFFSET + 1, CRAFT_CANCEL, REROLL_RIFTS])
        mask = _with_craft_actions(torch.zeros(6, dtype=torch.bool), actions)
        self.assertEqual(mask.tolist(), [False, False, True, True, True, False])

    def test_existing_shop_mask_is_kept(self):
        actions = torch.tensor([SHOP_OFFSET, SHOP_DONE - 1, REROLL_RIFTS])
        base = (actions >= SHOP_OFFSET) & (actions < SHOP_DONE)
        self.assertEqual(_with_craft_actions(base, actions).tolist(), [True, True, False])

    def test_missing_shop_mask(self):
        actions = torch.tensor([CRAFT_CANCEL, REROLL_RIFTS])
        self.assertEqual(_with_craft_actions(None, actions).tolist(), [True, False])


class AtomicSaveTests(unittest.TestCase):
    def test_round_trip_and_no_leftover_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            atomic_torch_save({"x": torch.arange(3)}, path)
            atomic_torch_save({"x": torch.arange(5)}, path)
            self.assertEqual(torch.load(path)["x"].tolist(), [0, 1, 2, 3, 4])
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["model.pt"])

    def test_failed_save_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            atomic_torch_save({"x": 1}, path)
            with mock.patch.object(fileio.torch, "save", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    atomic_torch_save({"x": 2}, path)
            self.assertEqual(torch.load(path)["x"], 1)
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["model.pt"])

    def test_replace_retries_on_permission_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            real = fileio.os.replace
            calls = []

            def flaky(source, target):
                calls.append(1)
                if len(calls) < 3:
                    raise PermissionError("in use")
                return real(source, target)

            with mock.patch.object(fileio.os, "replace", side_effect=flaky):
                atomic_torch_save({"x": 7}, path, delay=0.0)
            self.assertEqual(len(calls), 3)
            self.assertEqual(torch.load(path)["x"], 7)

    def test_replace_gives_up_after_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            with mock.patch.object(fileio.os, "replace", side_effect=PermissionError("in use")) as replace:
                with self.assertRaises(PermissionError):
                    atomic_torch_save({"x": 7}, path, delay=0.0)
            self.assertEqual(replace.call_count, 5)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
