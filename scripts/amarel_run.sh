#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PTPG_REMOTE_ROOT:-/scratch/nt612/Github/Patent-to-Price Gap}"
JOB_ID="${PTPG_JOB_ID:-55330454}"
PYTHON_BIN="${PTPG_PYTHON:-/cache/home/nt612/.conda/envs/ml_core/bin/python}"
CPUS="${PTPG_CPUS:-4}"
MEM="${PTPG_MEM:-24G}"
RUN_ID="${PTPG_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"

JOB_STATE="$(squeue -h -j "${JOB_ID}" -o "%T" 2>/dev/null | head -n 1 || true)"
if [[ "${JOB_STATE}" != "RUNNING" ]]; then
  echo "Refusing to run: SLURM job ${JOB_ID} is not RUNNING (state='${JOB_STATE:-missing}')." >&2
  echo "Start or restore the requested compute allocation before launching pipeline stages." >&2
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/logs/${RUN_ID}"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

if [[ "$#" -lt 1 ]]; then
  echo "Usage: scripts/amarel_run.sh <ptpg-cli-subcommand> [args...]" >&2
  exit 2
fi

LOG="${PROJECT_ROOT}/logs/${RUN_ID}/$1.out"
echo "run_id=${RUN_ID}" | tee "${LOG}"
echo "project_root=${PROJECT_ROOT}" | tee -a "${LOG}"
echo "job_id=${JOB_ID}" | tee -a "${LOG}"
echo "command=python -m ptpg.cli --root ${PROJECT_ROOT} $*" | tee -a "${LOG}"

srun --jobid="${JOB_ID}" --overlap -N1 -n1 --cpus-per-task="${CPUS}" --mem="${MEM}" \
  "${PYTHON_BIN}" -m ptpg.cli --root "${PROJECT_ROOT}" "$@" 2>&1 | tee -a "${LOG}"
