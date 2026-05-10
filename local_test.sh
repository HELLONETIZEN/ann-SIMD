#!/bin/bash

# 检查输入参数
if [ "$1" != "x86" ] && [ "$1" != "arm" ]; then
    echo "使用方法: ./local_test.sh [x86|arm]"
    exit 1
fi

PLATFORM=$1
SOURCE_FILE="main.cc"
OUTPUT_BIN="main_$PLATFORM"

# 基础编译参数（保留你图片中的参数）
# 建议将 -O2 升级为 -O3 以获得更好的 SIMD 自动向量化效果
COMMON_FLAGS="-O2 -fopenmp -lpthread -std=c++11"

if [ "$PLATFORM" == "x86" ]; then
    echo "--- 正在进行 x86 原生编译 ---"
    g++ $SOURCE_FILE -o $OUTPUT_BIN $COMMON_FLAGS -march=native
    
    if [ $? -eq 0 ]; then
        echo "--- 编译成功，正在本地运行 (x86) ---"
        ./$OUTPUT_BIN
    fi

elif [ "$PLATFORM" == "arm" ]; then
    echo "--- 正在进行 ARM 交叉编译 ---"
    # 使用交叉编译器，添加 -static 确保 QEMU 运行环境完整 [cite: 22, 27, 30]
    # 添加 ARMv8 Neon 指令集开关 
    aarch64-linux-gnu-g++ $SOURCE_FILE -o $OUTPUT_BIN $COMMON_FLAGS -march=armv8-a+simd -static
    
    if [ $? -eq 0 ]; then
        echo "--- 编译成功，正在通过 QEMU 模拟运行 (ARM) ---"
        # 使用 QEMU 用户态模式引导 [cite: 31, 39]
        qemu-aarch64 ./$OUTPUT_BIN
    fi
fi