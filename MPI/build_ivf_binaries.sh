#!/bin/sh
set -e

mpic++ test_ivf_mpi_query.cc -o main_query -O2 -march=native -std=c++11 -fopenmp
mpic++ test_ivf_mpi_hybrid_query.cc -o main_hybrid_query -O2 -march=native -std=c++11 -fopenmp
mpic++ test_ivf_mpi_optimized_query.cc -o main_optimized_query -O2 -march=native -std=c++11 -fopenmp
mpic++ test_ivf_mpi_base_shard_query.cc -o main_base_shard_query -O2 -march=native -std=c++11 -fopenmp
mpic++ test_ivf_mpi_build_strategy.cc -o main_build_strategy -O2 -march=native -std=c++11 -fopenmp

if [ -f test_ivf_optimized_smoke.cc ]; then
    g++ test_ivf_optimized_smoke.cc -o test_ivf_optimized_smoke -O2 -march=native -std=c++11 -fopenmp
fi

if [ -f test_ivf_prefetch_sweep.cc ]; then
    g++ test_ivf_prefetch_sweep.cc -o test_ivf_prefetch_sweep -O2 -march=native -std=c++11 -fopenmp
fi

echo "Built IVF binaries: main_query main_hybrid_query main_optimized_query main_base_shard_query main_build_strategy"
