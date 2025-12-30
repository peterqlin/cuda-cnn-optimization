#!/bin/bash
#SBATCH --job-name="Milestone3"
#SBATCH --output="Milestone3.out"
#SBATCH --error="Milestone3.err"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=12G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="projects"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 00:25:00

# TODO: change line 10 to #SBATCH --constraint="projects" when not using nsight-compute, otherwise use #SBATCH --constraint="projects,perf,nvperf"

module reset
module load cuda

echo -e "job $SLURM_JOBID is starting on `hostname`\n\n"

srun ./m3 10000 > m3.out
# { time srun ./m3 100 > m3_op_5_100.out; } 2> m3_op_5_time_100.out
# { time srun ./m3 1000 > m3_op_5_1k.out; } 2> m3_op_5_time_1k.out
# { time srun ./m3 10000 > m3_op_5_10k.out; } 2> m3_op_5_time_10k.out

# Generate nsys profile information, output will be in profile.out and report.nsys-rep
# srun nsys profile --stats=true ./m3 > profile.out

# Generate ncu profile information, output will be in analysis_file.ncu-rep
# srun ncu --set full -f -o op_5_fp16_analysis ./m3 > m3.out
# TODO: change `all` to `full` when not using tensor cores
# TODO: change profile to do ALL (not just full) for tensor cores