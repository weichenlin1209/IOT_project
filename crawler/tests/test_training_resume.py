import json
import os
import tempfile
import unittest
from pathlib import Path

from yt_tool.trainer import find_latest_resume_checkpoint, validate_resume_checkpoint


def _create_checkpoint(path, global_step, complete=True):
    path.mkdir(parents=True, exist_ok=True)
    (path / "trainer_state.json").write_text(
        json.dumps({"global_step": global_step}), encoding="utf-8"
    )
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (path / "adapter_model.safetensors").touch()
    if complete:
        for filename in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (path / filename).touch()


class TrainingResumeTests(unittest.TestCase):
    def test_validate_resume_checkpoint_returns_absolute_path_and_step(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "checkpoint-1000"
            _create_checkpoint(checkpoint, 1000)

            info = validate_resume_checkpoint(checkpoint)

        self.assertEqual(info["path"], os.path.abspath(checkpoint))
        self.assertEqual(info["global_step"], 1000)

    def test_validate_resume_checkpoint_rejects_adapter_only_folder(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "adapter-only"
            _create_checkpoint(checkpoint, 1000, complete=False)

            with self.assertRaisesRegex(ValueError, "optimizer.pt"):
                validate_resume_checkpoint(checkpoint)

    def test_latest_checkpoint_uses_numeric_order_and_skips_incomplete(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            _create_checkpoint(output_dir / "checkpoint-750", 750)
            _create_checkpoint(output_dir / "checkpoint-1000", 1000)
            _create_checkpoint(output_dir / "checkpoint-2000", 2000, complete=False)

            info = find_latest_resume_checkpoint(output_dir)

        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info["global_step"], 1000)
        self.assertEqual(info["path"], str(output_dir / "checkpoint-1000"))


if __name__ == "__main__":
    unittest.main()
