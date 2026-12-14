#!/bin/bash
# experiments/submit_experiment.sbatch  -- SLURM template for one sibling run.
#
# Submit (from the repository root):
#   CONFIG=4sheet RES=pilot NDAYS=400 sbatch experiments/submit_experiment.sbatch
#   CONFIG=3sheet RES=pilot NDAYS=400 sbatch experiments/submit_experiment.sbatch
# (sbatch exports your environment by default, so the variables above reach the job.)
#
# One-time Julia environment setup on the cluster (adds what the repo Project.toml lacks):
#   julia --project=. -e 'using Pkg; Pkg.add(["CUDA","PyPlot","KrylovKit"]); Pkg.instantiate()'
#
# If the job reaches its wall-time guard it checkpoints, exits with code 3, and (with
# AUTO_RESUBMIT=1) submits itself again; the run continues from checkpoint_latest.jld2.
#
#SBATCH --job-name=qg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1                 # <<< edit: GPU request for your cluster
#SBATCH --time=12:00:00              # <<< edit: keep in sync with WALL_HOURS below
#SBATCH --output=slurm-%x-%j.out     # <<< edit: log location
## #SBATCH --partition=...           # <<< edit
## #SBATCH --account=...             # <<< edit

set -u
# ---------------- edit for your cluster ----------------
# module load julia cuda             # <<< edit: however Julia/CUDA are provided
export QG_OUT="${QG_OUT:-/REPLACE/WITH/YOUR/OUTPUT/PATH/}"     # or set base_path in run_experiment.jl
export USE_GPU="${USE_GPU:-1}"
export WALL_HOURS="${WALL_HOURS:-11.5}"                         # a little less than --time
# ---------------- run settings (defaults; override at submission) ----------------
export CONFIG="${CONFIG:-4sheet}"
export RES="${RES:-pilot}"
export NDAYS="${NDAYS:-400}"
export SEED="${SEED:-1234}"
export TRACER="${TRACER:-0}"
export CKPT_DAYS="${CKPT_DAYS:-20}"
export AUTO_RESUBMIT="${AUTO_RESUBMIT:-0}"

cd "${SLURM_SUBMIT_DIR:-.}"
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "job $SLURM_JOB_ID on $(hostname): CONFIG=$CONFIG RES=$RES NDAYS=$NDAYS USE_GPU=$USE_GPU TRACER=$TRACER"

julia --project=. experiments/run_experiment.jl
rc=$?
echo "julia exit code: $rc"

if [ "$rc" -eq 3 ] && [ "$AUTO_RESUBMIT" = "1" ]; then
    echo "run incomplete (wall-time guard): resubmitting"
    sbatch "${SLURM_SUBMIT_DIR}/experiments/submit_experiment.sbatch"
fi
exit $rc
