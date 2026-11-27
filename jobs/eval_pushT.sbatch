#!/bin/bash
#SBATCH -J eval_pushT
#SBATCH -p 3090,P100
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -o jobs/logs/%x-%j.out

export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/.local/share/mamba"
eval "$("$MAMBA_EXE" shell hook --shell bash)"
micromamba activate robodiff

cd ~/robotic_mva2026/diffusion_policy
export MUJOCO_GL=egl

nvidia-smi
python eval.py \
  --checkpoint ../checkpoints/epoch=0550-test_mean_score=0.969.ckpt \
  --output_dir data/pusht_eval_output_${SLURM_JOB_ID} \
  --device cuda:0
