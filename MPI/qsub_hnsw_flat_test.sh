#!/bin/sh
#PBS -N qsub_hnsw_flat_test
#PBS -e test_hnsw_flat.e
#PBS -o test_hnsw_flat.o
#PBS -l nodes=1:ppn=8

# Submit with:
#   qsub qsub_hnsw_flat_test.sh
#
# Build binary before submitting:
#   g++ test_hnsw_flat.cc -o test_hnsw_flat -O2 -march=native -std=c++11 -fopenmp
#
# Purpose:
#   Test HNSW flat algorithm with cached indices.
#   Phase 1: Build HNSW indices with different parameters
#   Phase 2: Search/Batch queries using pre-built indices

PROJECT=ann
MASTER=master_ubss1

# ==========================================
# 固定参数
# ==========================================
export ANN_DATA_PATH=/anndata/
export ANN_K=50

# ==========================================
# Phase 1: Index Build
# 格式: M_efConstruction
# ==========================================
# PHASE1_BUILD_CONFIGS="16_150 16_200 32_200 32_300"
PHASE1_BUILD_CONFIGS="16_150"

# ==========================================
# Phase 2: Search/Batch queries
# ==========================================
# PHASE2_EF_SEARCH_LIST="64 128 256 512"
# PHASE2_BATCH_SIZE_LIST="100 500 2000"
# PHASE2_SEARCH_THREADS_LIST="1 4 8"
PHASE2_EF_SEARCH_LIST="64"
PHASE2_BATCH_SIZE_LIST="100"
PHASE2_SEARCH_THREADS_LIST="1"

# ==========================================
# 路径
# ==========================================
PROJECT_DIR="/home/${USER}/${PROJECT}"
REMOTE_DIR="/home/${USER}"
RUN_TAG="hnsw_flat_test_$(date +%Y%m%d_%H%M%S)"

MASTER_FILE_DIR="${PROJECT_DIR}/file"
MASTER_INDEX_DIR="${MASTER_FILE_DIR}/indices"

REMOTE_FILE_DIR="${REMOTE_DIR}/file"
REMOTE_OUT_DIR="${REMOTE_FILE_DIR}/${RUN_TAG}"
REMOTE_INDEX_DIR="${REMOTE_FILE_DIR}/indices"
HNSW_OUTPUT_DIR="${REMOTE_OUT_DIR}/logs"

mkdir -p "${REMOTE_INDEX_DIR}" "${HNSW_OUTPUT_DIR}"



TOTAL_SLOTS=$(wc -l < "$PBS_NODEFILE")
NODES=$(cat "$PBS_NODEFILE" | sort | uniq)

ssh "${MASTER}" "mkdir -p ${MASTER_INDEX_DIR}" 1>&2

for node in $NODES; do
    ssh "${node}" "mkdir -p ${REMOTE_FILE_DIR} ${REMOTE_INDEX_DIR}" 1>&2

    scp "${MASTER}:${PROJECT_DIR}/test_hnsw_flat" \
        "${node}:${REMOTE_DIR}/test_hnsw_flat" 1>&2

    # 复制 master 上已有的固定索引目录到计算节点
    scp -r "${MASTER}:${MASTER_INDEX_DIR}" \
        "${node}:${REMOTE_FILE_DIR}/" 1>&2 2>/dev/null || true
done

{
    echo "HNSW flat benchmark run: ${RUN_TAG}"
    echo "PROJECT=${PROJECT}"
    echo "PROJECT_DIR=${PROJECT_DIR}"
    echo "TOTAL_SLOTS=${TOTAL_SLOTS}"
    echo "ANN_DATA_PATH=${ANN_DATA_PATH}"
    echo "ANN_K=${ANN_K}"
    echo "PHASE1_BUILD_CONFIGS=${PHASE1_BUILD_CONFIGS}"
    echo "PHASE2_EF_SEARCH_LIST=${PHASE2_EF_SEARCH_LIST}"
    echo "PHASE2_BATCH_SIZE_LIST=${PHASE2_BATCH_SIZE_LIST}"
    echo "PHASE2_SEARCH_THREADS_LIST=${PHASE2_SEARCH_THREADS_LIST}"
    echo "REMOTE_FILE_DIR=${REMOTE_FILE_DIR}"
    echo "REMOTE_OUT_DIR=${REMOTE_OUT_DIR}"
    echo "REMOTE_INDEX_DIR=${REMOTE_INDEX_DIR}"
    echo "HNSW_OUTPUT_DIR=${HNSW_OUTPUT_DIR}"
    echo "MASTER_FILE_DIR=${MASTER_FILE_DIR}"
    echo "MASTER_INDEX_DIR=${MASTER_INDEX_DIR}"
    echo ""
} > "${REMOTE_OUT_DIR}/summary.log"

# ==========================================
# Phase 1: Build indices
# ==========================================
echo "========================================" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Phase 1] Building HNSW indices" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "========================================" | tee -a "${REMOTE_OUT_DIR}/summary.log"

for config in $PHASE1_BUILD_CONFIGS; do
    M=${config%_*}
    efConstruction=${config#*_}
    index_name="hnsw_M${M}_efC${efConstruction}.index"
    index_path="${REMOTE_INDEX_DIR}/${index_name}"

    if [ -s "${index_path}" ]; then
        echo "[Phase1] Reuse existing index: ${index_path}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
        continue
    fi
    echo "[Phase1] Building index: ${index_name}, M=${M}, efConstruction=${efConstruction}" | tee -a "${REMOTE_OUT_DIR}/summary.log"

    (
    echo "=== BUILD_META_BEGIN ==="
    echo "run_tag=${RUN_TAG}"
    echo "phase=phase1_build"
    echo "index_name=${index_name}"
    echo "index_path=${index_path}"
    echo "M=${M}"
    echo "efConstruction=${efConstruction}"
    echo "build_threads=8"
    echo "ANN_DATA_PATH=${ANN_DATA_PATH}"
    echo "ANN_K=${ANN_K}"
    echo "REMOTE_INDEX_DIR=${REMOTE_INDEX_DIR}"
    echo "HNSW_OUTPUT_DIR=${HNSW_OUTPUT_DIR}"
    echo "=== BUILD_META_END ==="
    echo "=== PROGRAM_OUTPUT_BEGIN ==="

    ANN_K="${ANN_K}" \
        "${REMOTE_DIR}/test_hnsw_flat" build "${M}" "${efConstruction}" 8 "${index_name}"

    status=$?
    echo "=== PROGRAM_OUTPUT_END status=${status} ==="
    exit ${status}
) > "${HNSW_OUTPUT_DIR}/${index_name}.build.log" 2>&1

build_status=$?

if [ ${build_status} -eq 0 ] && [ -s "${index_path}" ]; then
    echo "[Phase1] ✓ Built ${index_path}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
else
    echo "[Phase1] ✗ Failed to build ${index_path}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
    continue
fi

done

# ==========================================
# Phase 2: Search queries using built indices
# ==========================================
echo "========================================" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Phase 2] Searching with built indices" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "========================================" | tee -a "${REMOTE_OUT_DIR}/summary.log"

for config in $PHASE1_BUILD_CONFIGS; do
    M=${config%_*}
    efConstruction=${config#*_}
    index_name="hnsw_M${M}_efC${efConstruction}.index"
    index_path="${REMOTE_INDEX_DIR}/${index_name}"

if [ ! -s "${index_path}" ]; then
    echo "[Phase2] ✗ Missing index: ${index_path}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
    continue
fi

    for ef_search in $PHASE2_EF_SEARCH_LIST; do
        for batch_size in $PHASE2_BATCH_SIZE_LIST; do
            for search_threads in $PHASE2_SEARCH_THREADS_LIST; do
                label="M${M}_efC${efConstruction}_efS${ef_search}_bs${batch_size}_t${search_threads}"

                echo "[Phase2] Batch search: ${label}" | tee -a "${REMOTE_OUT_DIR}/summary.log"

                (
                    echo "=== SEARCH_META_BEGIN ==="
                    echo "run_tag=${RUN_TAG}"
                    echo "phase=phase2_search"
                    echo "label=${label}"
                    echo "index_name=${index_name}"
                    echo "index_path=${index_path}"
                    echo "M=${M}"
                    echo "efConstruction=${efConstruction}"
                    echo "efSearch=${ef_search}"
                    echo "batch_size=${batch_size}"
                    echo "search_threads=${search_threads}"
                    echo "ANN_K=${ANN_K}"
                    echo "REMOTE_INDEX_DIR=${REMOTE_INDEX_DIR}"
                    echo "HNSW_OUTPUT_DIR=${HNSW_OUTPUT_DIR}"
                    echo "=== SEARCH_META_END ==="
                    echo "=== PROGRAM_OUTPUT_BEGIN ==="

                    ANN_K="${ANN_K}" \
                        "${REMOTE_DIR}/test_hnsw_flat" batch "${ef_search}" "${batch_size}" "${search_threads}" "${index_name}"

                    status=$?
                    echo "=== PROGRAM_OUTPUT_END status=${status} ==="
                    exit ${status}
                ) > "${HNSW_OUTPUT_DIR}/${label}.search.log" 2>&1

                search_status=$?

                if [ ${search_status} -eq 0 ]; then
                    echo "[Phase2] ✓ Completed ${label}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
                else
                    echo "[Phase2] ✗ Failed ${label}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
                fi
            done
        done
    done
done

echo "" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "========================================" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] outputs are in ${REMOTE_OUT_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] indices cached in ${REMOTE_INDEX_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] logs in ${HNSW_OUTPUT_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "========================================" | tee -a "${REMOTE_OUT_DIR}/summary.log"

ssh "${MASTER}" "mkdir -p ${MASTER_RUN_ROOT} ${MASTER_INDEX_DIR}" 1>&2

echo "[Done] outputs are in ${REMOTE_OUT_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] indices cached in ${REMOTE_INDEX_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] logs in ${HNSW_OUTPUT_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"

# 回传整个 file 目录：包含本次时间戳结果 + 固定 indices
scp -r "${REMOTE_DIR}/file/" "${MASTER}:${PROJECT_DIR}/" 2>&1