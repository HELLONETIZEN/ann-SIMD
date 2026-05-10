#!/bin/bash
# build_all.sh — 编译三个测试程序
set -e

CXX=${CXX:-g++}
FLAGS="-O2 -march=armv8.2-a+fp16 -fopenmp -lpthread -std=c++11"

echo "Building test1_n_k_sweep..."
$CXX test1_n_k_sweep.cc -o test1_n_k_sweep $FLAGS

echo "Building test2_p_tradeoff..."
$CXX test2_p_tradeoff.cc -o test2_p_tradeoff $FLAGS

echo "Building test3_pq_m_sweep..."
$CXX test3_pq_m_sweep.cc -o test3_pq_m_sweep $FLAGS

echo ""
echo "Done. Run:"
echo "  ./test1_n_k_sweep"
echo "  ./test2_p_tradeoff"
echo "  ./test3_pq_m_sweep"
