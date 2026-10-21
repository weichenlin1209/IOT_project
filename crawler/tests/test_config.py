import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QCoreApplication

from yt_tool import config


class ConfigManagerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QCoreApplication.instance() or QCoreApplication([])

    def test_settings_load_save_and_path_sync(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_file = os.path.join(temp_dir, "settings.json")
            essential_dir = os.path.join(temp_dir, "essential")
            with patch.object(config, "CONFIG_FILE", config_file), \
                 patch.object(config, "ESSENTIAL_DIR", essential_dir):
                manager = config.ConfigManager()
                self.assertEqual(manager.get("ui_language"), "zh-tw")

                manager.set("root_workspace", os.path.join(temp_dir, "workspace"))
                self.assertEqual(
                    manager.get("crawler_output_dir"),
                    os.path.join(temp_dir, "workspace", "Datasets_Raw"),
                )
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
                manager = config.ConfigManager()
                new_root = os.path.join(data_dir, "YTDownload")
                self.assertEqual(manager.get("root_workspace"), new_root)
                self.assertEqual(manager.get("t1_root_dir"), new_root)
                self.assertEqual(manager.get("crawler_output_dir"), os.path.join(new_root, "Datasets_Raw"))
                self.assertEqual(manager.get("dataset_output_dir"), os.path.join(new_root, "Datasets_Processed"))

                with open(config_file, "r", encoding="utf-8") as file:
                    saved = json.load(file)
                self.assertEqual(saved["root_workspace"], new_root)


if __name__ == "__main__":
    unittest.main()
