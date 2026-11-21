import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from yt_tool import config


class _SignalStub:
    def __init__(self):
        self._slots = []

    def connect(self, slot):
        self._slots.append(slot)

    def disconnect(self, slot):
        try:
            self._slots.remove(slot)
        except ValueError:
            raise RuntimeError("Slot is not connected")

    def emit(self, *args):
        for slot in list(self._slots):
            slot(*args)


class _SignalsStub:
    def __init__(self):
        self._signals = {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._signals:
            self._signals[name] = _SignalStub()
        return self._signals[name]

    def blockSignals(self, dummy_flag):
        return False


class ConfigManagerTests(unittest.TestCase):
    def _create_manager(self):
        return config.ConfigManager(signals=_SignalsStub())

    def test_settings_load_save_and_path_sync(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_file = os.path.join(temp_dir, "settings.json")
            essential_dir = os.path.join(temp_dir, "essential")
            with patch.object(config, "CONFIG_FILE", config_file), \
                 patch.object(config, "ESSENTIAL_DIR", essential_dir):
                manager = self._create_manager()
                self.assertEqual(manager.get("ui_language"), "zh-tw")

                manager.set("root_workspace", os.path.join(temp_dir, "workspace"))
                self.assertEqual(
                    manager.get("crawler_output_dir"),
                    os.path.join(temp_dir, "workspace", "Datasets_Raw"),
                )
                expected_out_dir = os.path.join(temp_dir, "custom_out")
                manager.set("t4_output_dir", expected_out_dir)
                self.assertEqual(manager.get("t5_model_path"), expected_out_dir)

                manager.set("t5_model_path", "meta-llama/Llama-3.2-3B-Instruct")
                self.assertEqual(manager.get("t4_output_dir"), expected_out_dir)
                manager.save()
                self.assertTrue(os.path.exists(config_file))
                self.assertTrue(os.path.isdir(os.path.join(essential_dir, "Temp")))

    def test_load_migrates_legacy_workspace_paths_into_data_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            software_dir = os.path.join(temp_dir, "crawler")
            data_dir = os.path.join(software_dir, "data")
            old_root = os.path.join(temp_dir, "YTDownload")
            config_file = os.path.join(data_dir, "settings.json")
            essential_dir = os.path.join(data_dir, "essential")
            os.makedirs(data_dir)
            with open(config_file, "w", encoding="utf-8") as file:
                json.dump({
                    "root_workspace": old_root,
                    "t1_root_dir": old_root,
                    "crawler_output_dir": os.path.join(old_root, "Datasets_Raw"),
                    "t2_out_dir": os.path.join(old_root, "Datasets_Raw"),
                    "dataset_output_dir": os.path.join(old_root, "Datasets_Processed"),
                    "t3_out_dir": os.path.join(old_root, "Datasets_Processed"),
                }, file)

            with patch.object(config, "CONFIG_FILE", config_file), \
                 patch.object(config, "ESSENTIAL_DIR", essential_dir), \
                 patch.object(config, "SOFTWARE_DIR", Path(software_dir)), \
                 patch.object(config, "DATA_DIR", Path(data_dir)):
                manager = self._create_manager()
                new_root = os.path.join(data_dir, "YTDownload")
                self.assertEqual(manager.get("root_workspace"), new_root)
                self.assertEqual(manager.get("t1_root_dir"), new_root)
                self.assertEqual(manager.get("crawler_output_dir"), os.path.join(new_root, "Datasets_Raw"))
                self.assertEqual(manager.get("dataset_output_dir"), os.path.join(new_root, "Datasets_Processed"))

                with open(config_file, "r", encoding="utf-8") as file:
                    saved = json.load(file)
                self.assertEqual(saved["root_workspace"], new_root)

    def test_root_workspace_sync_preserves_custom_t5_model_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_file = os.path.join(temp_dir, "settings.json")
            essential_dir = os.path.join(temp_dir, "essential")
            with patch.object(config, "CONFIG_FILE", config_file), \
                 patch.object(config, "ESSENTIAL_DIR", essential_dir):
                manager = self._create_manager()
                received_t4 = []
                received_t5 = []
                def slot_t4(value):
                    received_t4.append(value)

                def slot_t5(value):
                    received_t5.append(value)
                manager.signals.sync_models_out.connect(slot_t4)
                manager.signals.sync_inference_model.connect(slot_t5)
                try:
                    manager.set("root_workspace", os.path.join(temp_dir, "ws_one"))
                    manager.set("t5_model_path", "meta-llama/Llama-3.2-3B-Instruct")
                    received_t4.clear()
                    received_t5.clear()

                    manager.set("root_workspace", os.path.join(temp_dir, "ws_two"))
                    expected_t4 = os.path.join(temp_dir, "ws_two", "Trained_Models", "Checkpoints")
                    self.assertEqual(manager.get("t4_output_dir"), expected_t4)
                    self.assertEqual(manager.get("t5_model_path"), "meta-llama/Llama-3.2-3B-Instruct")
                    self.assertEqual(received_t4, [expected_t4])
                    self.assertEqual(received_t5, [])
                finally:
                    for sig, slot in (
                        (manager.signals.sync_models_out, slot_t4),
                        (manager.signals.sync_inference_model, slot_t5),
                    ):
                        try:
                            sig.disconnect(slot)
                        except RuntimeError:
                            pass


if __name__ == "__main__":
    unittest.main()
