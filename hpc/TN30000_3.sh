#!/bin/sh
### -- specify queue --
#BSUB -q milan
### -- set the job name --
#BSUB -J extrusion
### -- ask for number of cores (default: 1) --
#BSUB -n 128
### -- specify that the cores must be on the same host (hosts or block) --
#BSUB -R "span[block=64]"
### -- select the machine --
###BSUB -R "select[model == XeonGold6342]"
### -- specify that we need GB's of memory per core/slot --
#BSUB -R "rusage[mem=10GB]"
### -- specify that we want the job to get killed if it exceeds GB's per core/slot --
#BSUB -M 10GB
### -- set walltime limit: hh:mm --
#BSUB -W 24:00
### -- set the email address --
#BSUB -u zeyha@dtu.dk
### -- send notification at start --
#BSUB -B
### -- send notification at completion --
#BSUB -N
### -- specify the output and error file. %J is the job-id --
### -- -o and -e mean append, -oo and -eo mean overwrite --
#BSUB -o output_%J.log
#BSUB -e error_%J.log
# here follow the command you want to execute
source $HOME/miniconda3/bin/activate
conda activate sf_env
### mpirun python3 6000modes_2.py > 6000modes_2.out
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mpirun python3 GBS_fast_v2_3.py > GBS_fast_v2_3.out