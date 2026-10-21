import os
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
