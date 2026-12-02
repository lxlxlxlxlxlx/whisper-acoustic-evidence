"""Paths for the standalone CTranslate2 weight-edit experiments."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("WSP_MODEL_DIR", PROJECT_ROOT / "whisper-turbo")).resolve()
DATASETS_DIR = Path(os.environ.get("WSP_DATASETS_DIR", PROJECT_ROOT / "datasets")).resolve()
WORK_DIR = Path(os.environ.get("WSP_WORK_DIR", PROJECT_ROOT / "work")).resolve()
EDITS_DIR = Path(os.environ.get("WSP_EDITS_DIR", PROJECT_ROOT / "edits")).resolve()
LOGS_DIR = Path(os.environ.get("WSP_LOGS_DIR", PROJECT_ROOT / "logs")).resolve()
