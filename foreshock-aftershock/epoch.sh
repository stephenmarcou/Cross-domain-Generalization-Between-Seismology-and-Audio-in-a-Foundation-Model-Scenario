#!/bin/bash
#SBATCH --job-name=Wav2Vec_Seisbench    # A meaningful job name
#SBATCH --account=dslab_jobs
#SBATCH --output=out/10_epoch_fine_tuning_job.out    # <--- All stdout/stderr goes here
#SBATCH --error=err/10_epoch_fine_tuning_job.err     # Separate file for errors (optional)
#SBATCH --time=4:00:00
#SBATCH --mem=15G
#SBATCH --partition=jobs
#SBATCH --gpus=1
#SBATCH --mail-type=BEGIN,END,FAIL,ALL  # <--- NEW: Request email alerts

# ----------------
# Setup Environment
# ----------------
echo "Starting job on $(hostname) at $(date)"

echo "activating venv"
conda init
conda activate EQ_AUD

echo "starting"
python downstream.py


echo "Job finished at $(date)"

echo "done, deactivation venv"
conda deactivate
