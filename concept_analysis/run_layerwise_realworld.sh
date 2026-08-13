#!/bin/bash
# =============================================================================
# Within-model layer-wise concept analysis on realworld2016.
#
# Runs extract -> discover -> intra-model layer x layer alignment for the
# foundation models, each at its preferred body position.
#
# Two modes (checkpoint source):
#   pretrained (default) -> released FM backbones (NormWear/UniMTS .pth,
#                           ElderNet/OxfordSSL via torch.hub). FMs only —
#                           baselines have no pretrained weights.
#                           Output -> concept_analysis/results/
#   finetuned            -> sensor_position full-finetune checkpoints; also
#                           includes the baselines.
#                           Output -> concept_analysis/results_finetuned/
#
# Submit:  sbatch concept_analysis/run_layerwise_realworld.sh            # pretrained
#          sbatch concept_analysis/run_layerwise_realworld.sh finetuned  # finetuned
# Monitor: squeue -u $USER ; tail -f logs/slurm/concept-rw_<jobid>.out
# =============================================================================
#SBATCH --job-name=concept
#SBATCH --partition=mpcg_smds.p
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --output=logs/slurm/concept_%j.out
#SBATCH --error=logs/slurm/concept_%j.err

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"
mkdir -p logs/slurm

# Mode: pretrained (default) or finetuned
MODE="${1:-pretrained}"
FT_FLAG=""
if [ "$MODE" = "finetuned" ]; then
    FT_FLAG="--finetuned"
elif [ "$MODE" != "pretrained" ]; then
    echo "Usage: sbatch $0 [pretrained|finetuned]"; exit 1
fi

echo "Node: $(hostname)  GPUs: ${CUDA_VISIBLE_DEVICES:-?}  Mode: $MODE  Started: $(date)"

# Concept analysis runs in the `nlmcd` env (NLMCD-ALIGN, umap, hdbscan).
if [ -n "${SLURM_JOB_ID:-}" ]; then
    module load Mamba CUDA
    conda activate nlmcd
fi

GPUS="${GPUS:-0 1 2 3}"
python concept_analysis/run_layerwise_analysis.py \
    --model all --dataset realworld2016 --gpu $GPUS $FT_FLAG

echo "Finished ($MODE): $(date)"
