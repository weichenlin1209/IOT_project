"""Paths for files owned by the crawler application."""

from pathlib import Path

SOFTWARE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = SOFTWARE_DIR / "data"
CONFIG_FILE = str(DATA_DIR / "yt_tool_config.json")
ESSENTIAL_DIR = str(DATA_DIR / "YT_Tool_Essential")
