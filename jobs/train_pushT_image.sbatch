#!/bin/bash
#SBATCH -J train_pushT_image
#SBATCH -p 3090
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH -o jobs/logs/%x-%j.out

SEED=${1:-42}

export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/.local/share/mamba"
eval "$("$MAMBA_EXE" shell hook --shell bash)"
micromamba activate robodiff

cd ~/robotic_mva2026/diffusion_policy
export MUJOCO_GL=egl

nvidia-smi
python train.py --config-dir=. --config-name=image_pusht_diffusion_policy_cnn.yaml \
  training.seed=${SEED} \
  training.device=cuda:0 \
  logging.mode=offline \
  dataloader.num_workers=6 val_dataloader.num_workers=6 \
  hydra.run.dir=data/outputs/pusht_image_seed${SEED}
