import os
from pathlib import Path

# Repository root (this file lives in <repo>/configs/).
REPO_ROOT = Path(__file__).resolve().parents[1]

# PATHS
#
# - COCO: path to the COCO root directory containing `train2017/`, `val2017/`
#   and `annotations/`. Override via the COCO_ROOT environment variable or by
#   editing the default below.
# - global_results_dir / global_log_dir: where checkpoints and W&B logs are
#   written. Default to `<repo>/outputs/...`; override via env vars if desired.
path_config = {
    "global_log_dir": os.environ.get("GLOBAL_LOG_DIR", str(REPO_ROOT / "outputs" / "logs")),
    "global_results_dir": os.environ.get("GLOBAL_RESULTS_DIR", str(REPO_ROOT / "outputs" / "results")),
    "COCO": os.environ.get("COCO_ROOT", "/path/to/COCO/"),
}
