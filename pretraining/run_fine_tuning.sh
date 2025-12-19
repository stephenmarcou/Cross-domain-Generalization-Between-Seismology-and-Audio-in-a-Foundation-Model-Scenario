#!/bin/bash
#SBATCH --job-name=Wav2Vec_Seisbench   
#SBATCH --account=dslab_jobs
#SBATCH --output=out/10_fine_tuning_job.out   
#SBATCH --error=err/10_fine_tuning_job.err     
#SBATCH --time=20:00:00
#SBATCH --mem=15G
#SBATCH --partition=jobs
#SBATCH --gpus=1
# ----------------
# Setup Environment
# ----------------
echo "Starting job on $(hostname) at $(date)"

echo "activating venv"
conda init
conda activate EQ_AUD

echo "starting model training"
python train_pretrained_model.py Z
python train_pretrained_model.py N
python train_pretrained_model.py E

echo "Job finished at $(date)"

echo "done, deactivation venv"
conda deactivate
