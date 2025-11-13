#!/bin/sh
#BSUB -q gpul40s
#BSUB -J MPS_testjob
# Start MPI ranks
#BSUB -n 30
# Ensure they are all on the same node
#BSUB -R "span[hosts=1]"
# Request 1 GPU, allow multiple processes to share it
#BSUB -gpu "num=1:mode=shared"
# Wall-clock time limit
#BSUB -W 4:00
# Request enough memory (adjust as needed)
#BSUB -R "rusage[mem=20GB]"
# Output logs
#BSUB -o gpu_%J.out
#BSUB -e gpu_%J.err
# Notifications (optional)
#BSUB -u zeyha@dtu.dk
#BSUB -B
#BSUB -N

# Load environment
source "$HOME/miniconda3/bin/activate"
conda activate sf_env

# Control number of threads
#export OMP_NUM_THREADS=1

# Use the number of processes given by LSF to start MPI
mpirun -np 30 \
       --bind-to core \
       python -u sampling6000_v2.py --gpn 1 --nmodes 6000 --iters 1
