#!/bin/bash
#SBATCH --job-name="Milestone2"
#SBATCH --output="Milestone2.out"
#SBATCH --error="Milestone2.err"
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

srun ./m2 10000 > m2.out
# { time srun ./m2 100 > m2_100.out; } 2> m2_time_100.out
# { time srun ./m2 1000 > m2_1k.out; } 2> m2_time_1k.out
# { time srun ./m2 10000 > m2_10k.out; } 2> m2_time_10k.out

# Generate nsys profile information, output will be in profile.out and report.nsys-rep
# srun nsys profile --stats=true ./m2 > profile.out

# Generate ncu profile information, output will be in analysis_file.ncu-rep
# srun ncu --set full -f -o baseline_analysis_file ./m2 > m2.out