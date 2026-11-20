#!/usr/bin/env bash
# Run the WheelLegged-RL pytest suite in a clean environment.
#
# Usage:
#   scripts/test.sh                # run all tests
#   scripts/test.sh -k symmetry    # forwarded to pytest
#   scripts/test.sh -x -q          # ditto
#
# Why this wrapper exists:
#   The user shell sources /opt/ros/humble/setup.bash, which prepends
#   /opt/ros/humble/lib/python3.10/site-packages to PYTHONPATH. pytest
#   scans every directory on sys.path for entry-point plugins, finds
#   ROS 2's launch_testing, and crashes importing it because the system
#   Python 3.10 is missing pyyaml. Clearing PYTHONPATH keeps the ROS
#   install intact while shielding this project from it.
#
# Isolation:
#   - PYTHONPATH is cleared (ROS paths dropped).
#   - PYTHONNOUSERSITE=1 so ~/.local/lib/pythonX.Y is skipped.
#   - MUJOCO_GL=disable so no GL context is attempted on headless runs.
#   - The project .venv Python is invoked explicitly, with no dependence
#     on `activate` or the caller's PATH.
#
# Exit code: pytest's own exit code is preserved.

set -euo pipefail

# Resolve the repository root from the script path so the wrapper works
# regardless of the caller's cwd. BASH_SOURCE[0] is this script; readlink -f
# resolves any symlinks.
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "${SCRIPT_PATH}")"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"

VENV_PY="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${VENV_PY}" ]]; then
  echo "error: ${VENV_PY} not found or not executable" >&2
  echo "       (expected the project .venv at ${REPO_ROOT}/.venv)" >&2
  exit 127
fi

cd "${REPO_ROOT}"

# Run pytest with an isolated Python environment. `env -u` drops variables
# entirely; explicit assignments then set only what we want.
exec env \
  -u PYTHONPATH \
  PYTHONNOUSERSITE=1 \
  MUJOCO_GL=disable \
  "${VENV_PY}" -m pytest "$@"
