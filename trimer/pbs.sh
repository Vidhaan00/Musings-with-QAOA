
#! /bin/bash
#PBS -N QAOA_trimer
#PBS -l nodes=1:ppn=1
###PBS -l mem=3GB
###PBS -l walltime=00:01:00
#PBS -q workq
#PBS -J 1-50
###PBS -j oe
###PBS -o stdout.log
###PBS -e stderr.log

cd $PBS_O_WORKDIR
source /opt/intel/oneapi/setvars.sh
python code_xy_new.py $PBS_ARRAY_INDEX > output_$PBS_ARRAY_INDEX.log 2> error_$PBS_ARRAY_INDEX.log
