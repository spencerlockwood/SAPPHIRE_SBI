#!/bin/bash -l
#SBATCH --job-name=saphfull
#SBATCH --account=durham
#SBATCH --partition=cosma8-ska
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=/cosma5/data/durham/dc-lock1/sapphire_sbi/logs/%x_%j.out
#SBATCH --error=/cosma5/data/durham/dc-lock1/sapphire_sbi/logs/%x_%j.err
#SBATCH --mail-user=stlock721@gmail.com
#SBATCH --mail-type=ALL
##SBATCH --dependency=afterok:<jobid>

source /cosma/apps/durham/dc-lock1/.venvs/sapphire_env/bin/activate
cd /cosma5/data/durham/dc-lock1/sapphire_sbi
# stderr capped at 100 MB so a runaway warning loop can't fill the disk
python -u /cosma/apps/durham/dc-lock1/SAPPHIRE_SBI/scripts/gen_training_set.py --config /cosma/apps/durham/dc-lock1/sapphire/demo/pandya26/scripts/fit_obs/config_obs_hmc.yaml --data_path /cosma/apps/durham/dc-lock1/sapphire/data/ \
    --n_sims 4000 --chunk 200 --num_cpus 100 --seed 696969 \
    --out /cosma5/data/durham/dc-lock1/sapphire_sbi/tng100_train_N4000_seed696969.npz 2> >(head -c 100000000 >&2)
