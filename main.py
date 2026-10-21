"""Launch the YouTube crawler desktop application."""

import os
import runpy
from pathlib import Path


def main():
    project_root = Path(__file__).resolve().parent
    os.chdir(project_root)
    runpy.run_module("crawler.application", run_name="__main__")


if __name__ == "__main__":
    main()
