"""Paths for files owned by the crawler application."""

from pathlib import Path

SOFTWARE_DIR = Path(__file__).resolve().parents[1]
CONFIG_FILE = str(SOFTWARE_DIR / "yt_tool_config.json")
ESSENTIAL_DIR = str(SOFTWARE_DIR / "YT_Tool_Essential")
