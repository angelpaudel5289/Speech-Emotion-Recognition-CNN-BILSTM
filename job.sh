#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=3:00:00
#SBATCH --job-name=ser_train
#SBATCH --account=PAS3361
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=11
#SBATCH --gpus-per-node=1

module load cuda/11.8.0
module load miniconda3/24.1.2-py310
conda activate local

cd ~/Programming-Challenge-AngelP-JohnnyZ-EvanS
export WANDB_MODE=disabled

RUN_NAME=run_11

python train.py --data_dir Dataset --results_dir results --team_name "AngelP-JohnnyZ-EvanS" --run_name $RUN_NAME
python test.py --test_dir Dataset/test --results_dir results --team_name "AngelP-JohnnyZ-EvanS" --run_name $RUN_NAME