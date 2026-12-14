#!/bin/bash
# Submit the 3sheet and 4sheet siblings with identical settings.
#   RES=pilot NDAYS=400 bash experiments/submit_siblings.sh
for C in 3sheet 4sheet; do
    CONFIG=$C sbatch --job-name="qg_${C}_${RES:-pilot}" "$(dirname "$0")/submit_experiment.sbatch"
done
