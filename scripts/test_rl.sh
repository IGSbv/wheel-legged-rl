#!/usr/bin/env bash
# Run Milestone 2.1 RL tests inside the .venv-rl venv.
#
# Usage: scripts/test_rl.sh [-k substr] [-v]
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "${SCRIPT_PATH}")"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"

RL_VENV_PY="${REPO_ROOT}/.venv-rl/bin/python"
if [[ ! -x "${RL_VENV_PY}" ]]; then
  echo "error: ${RL_VENV_PY} not found (expected the RL venv at ${REPO_ROOT}/.venv-rl)" >&2
  exit 127
fi

cd "${REPO_ROOT}"

exec env \
  -u PYTHONPATH \
  PYTHONNOUSERSITE=1 \
  MUJOCO_GL=disable \
  "${RL_VENV_PY}" -m pytest \
      tests/test_rl_environment.py \
      tests/test_rl_milestone_2_2a.py \
      tests/test_rl_milestone_2_2a_1.py \
      tests/test_rl_milestone_2_2a_2.py \
      tests/test_rl_milestone_2_2a_3.py \
      tests/test_rl_milestone_2_2a_4.py \
      tests/test_stage2.py \
      tests/test_stage3.py \
      "$@"
