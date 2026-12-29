#!/bin/bash
# TEMPLATE for a Slurm cluster. It has not been run on your cluster: partition,
# GPU request, time limit, modules and the way the model server is started are
# placeholders to adapt. On another scheduler, the only line that matters is the
# last one.
#
#   sbatch cluster/campaign.sbatch cluster/pilot.conf
#
#SBATCH --job-name=foxai-campaign
#SBATCH --output=Outputs/slurm-%j.out
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
##SBATCH --partition=<partition>
##SBATCH --gres=gpu:1          # needed only if this job also serves the model or computes embeddings on GPU

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# source /path/to/venv/bin/activate      # or: module load ... / conda activate ...

# The job can be requeued or submitted again after a time limit: the launcher
# skips the cells already done.
./run_campaign.sh "${1:?usage: sbatch cluster/campaign.sbatch <config file>}"
