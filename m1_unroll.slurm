#!/bin/bash
#SBATCH --job-name="Milestone1_Unroll"
#SBATCH --output="Milestone1_Unroll.out"
#SBATCH --error="Milestone1_Unroll.err"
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

{ time srun ./m1_unroll 100 > m1_unroll_1.out; } 2> m1_unroll_time_1.out
{ time srun ./m1_unroll 1000 > m1_unroll_2.out; } 2> m1_unroll_time_2.out
{ time srun ./m1_unroll 10000 > m1_unroll_3.out; } 2> m1_unroll_time_3.out
# srun compute-sanitizer ./m1_unroll 100 > m1_unroll.out # TODO: check for memory errors
# srun nsys profile --stats=true ./m1_unroll > profile.out # TODO: generate profile with nsight-systems
# srun ncu --set full -f -o analysis_file ./m1_unroll 10000 > unroll_ncu.out # TODO: generate profile with nsight-compute