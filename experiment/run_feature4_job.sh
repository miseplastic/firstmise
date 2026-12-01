#!/usr/bin/env bash
# Execute inside an allocated GPU job. Supply machine-specific paths as arguments.
set -euo pipefail
MODE="${1:?Usage: bash experiment/run_feature4_job.sh pilot|main|all BUNDLE RUN_ROOT YOLO CONDA_INIT [ENV_NAME] [--retry-failed]}"
BUNDLE="${2:?Provide the prepared reviewed bundle directory}"
RUN_ROOT="${3:?Provide a versioned output root directory}"
YOLO="${4:?Provide the verified YOLO checkout directory}"
CONDA_INIT="${5:?Provide the local conda.sh path}"
shift 5
ENV_NAME=microplastic-yolov5
if [[ $# -gt 0 && "$1" != --retry-failed ]]; then ENV_NAME="$1"; shift; fi
retry=()
if [[ $# -gt 0 && "$1" == --retry-failed ]]; then retry=(--retry-failed); shift; fi
case "$MODE" in pilot|main|all) ;; *) echo "Mode must be pilot, main or all" >&2; exit 2;; esac
if [[ $# -ne 0 ]]; then echo "Unexpected arguments: $*" >&2; exit 2; fi
# Make paths independent of the directory used by the scheduler.
BUNDLE="$(realpath "$BUNDLE")"
RUN_ROOT="$(realpath -m "$RUN_ROOT")"
YOLO="$(realpath "$YOLO")"
CONDA_INIT="$(realpath "$CONDA_INIT")"
set +u
source "$CONDA_INIT"
conda activate "$ENV_NAME"
set -u
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -f "$YOLO/.feature4-yolo-snapshot.json" ]]; then
  # YOLO's optional GitPython metadata is empty for the verified exported source tree.
  export GIT_PYTHON_REFRESH=quiet
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS="$YOLO/yolov5s.pt"
cd "$REPO"
mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/.job.lock"
flock -n 9 || { echo "Another job is using $RUN_ROOT" >&2; exit 1; }
# Compute nodes may mount the usual home configuration directory read-only.
export YOLO_CONFIG_DIR="$RUN_ROOT/.ultralytics"
export MPLCONFIGDIR="$RUN_ROOT/.matplotlib"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
test -w "$YOLO_CONFIG_DIR" && test -w "$MPLCONFIGDIR" || {
  echo "GPU job configuration directories must be writable: $RUN_ROOT" >&2; exit 1;
}
python -c 'import torch; assert torch.cuda.is_available(), "No allocated CUDA GPU"; print(torch.cuda.get_device_name(0))'
python experiment/run_training.py --bundle "$BUNDLE" --check

run_stage() {
  local mode="$1" project="$RUN_ROOT/$1" attempt
  local -a train_flags=() analysis_flags=()
  if [[ "$mode" == pilot ]]; then
    train_flags=(--pilot)
    analysis_flags=(--pilot)
  else
    train_flags=(--pilot-report "$RUN_ROOT/pilot/analysis/analysis.json")
  fi
  echo "=== $mode: train, predict, analyze ==="
  python experiment/run_training.py --bundle "$BUNDLE" --yolov5 "$YOLO" --weights "$WEIGHTS" \
    --project "$project" "${train_flags[@]}" "${retry[@]}"
  python experiment/run_training.py --bundle "$BUNDLE" --yolov5 "$YOLO" \
    --project "$project" --predict "${retry[@]}"
  if [[ -d "$project/analysis" ]]; then
    python - "$project" "$mode" <<'PY'
import sys
from pathlib import Path
from experiment.exposure.common import digest, read_json, require

project = Path(sys.argv[1])
output = project / "analysis"
report = read_json(output / "analysis.json")
require(report.get("status") == "completed" and report.get("is_pilot") is (sys.argv[2] == "pilot"),
        "Analysis is incomplete or belongs to a different stage")
require(report.get("config_sha256") == digest(project / "config.json"), "Analysis configuration changed")
require(bool(report.get("artifacts")), "No analysis artifacts recorded")
for name, sha in report["artifacts"].items():
    require(digest(output / name) == sha, f"Analysis output changed: {name}")
print(f"SKIP completed analysis: {output}")
PY
  else
    attempt="$(mktemp -d "$project/.analysis_attempt.XXXXXXXX")"
    python -m experiment.exposure.analyze --bundle "$BUNDLE" --project "$project" \
      --out "$attempt/result" "${analysis_flags[@]}"
    mv -T "$attempt/result" "$project/analysis"
    rmdir "$attempt"
  fi
}

case "$MODE" in
  all) run_stage pilot; run_stage main ;;
  *) run_stage "$MODE" ;;
esac
