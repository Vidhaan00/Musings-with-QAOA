
#! /bin/bash
#PBS -N QAOA_mps_15
#PBS -l nodes=1:ppn=32
###PBS -l mem=3GB
###PBS -l walltime=00:01:00
#PBS -q workq
###PBS -J 1-50
###PBS -j oe
###PBS -o stdout.log
###PBS -e stderr.log

###ulimit -s unlimited

cd $PBS_O_WORKDIR
source /opt/intel/oneapi/setvars.sh
python code_1.py > output_15.log 2> error.log
