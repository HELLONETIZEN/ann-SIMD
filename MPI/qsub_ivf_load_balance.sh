#!/bin/sh
#PBS -N qsub_ivf_lb
#PBS -e test_ivf_lb.e
#PBS -o test_ivf_lb.o
#PBS -l nodes=2:ppn=8

# Purpose:
#   Isolate and test the load balance bottleneck of the cluster_batch algorithm
#   by comparing static vs dynamic OpenMP scheduling.

PROJECT=ann
MASTER=master_ubss1

# 统一数据集配置
export ANN_DATASET="DEEP100K"
export ANN_DATA_PATH=/anndata/

export ANN_RUNS=${ANN_RUNS:-5}
export ANN_K=${ANN_K:-50}
export ANN_NLIST=${ANN_NLIST:-1024}
export ANN_MAX_ITER=${ANN_MAX_ITER:-15}
export ANN_BUILD_THREADS=${ANN_BUILD_THREADS:-4}
export ANN_OPT_PREFETCH_AHEAD=0
export ANN_CACHE_INDEX_DIR="/home/bingxing/file/indices"

# 测试矩阵
NQUERIES_LIST="2000 6000"
NPROBE_LIST="64 128"
COMBO_LIST="2:4 4:2 4:4"

# 核心修改：只测 cluster_batch，避免浪费算力去测本来就很均衡的 query 模式
HYBRID_MODE_LIST="cluster_batch"
SCHEDULE_LIST="static dynamic"

# 同样关闭 optimized_query 的重复测试
INCLUDE_OPTIMIZED=0

PROJECT_DIR="/home/${USER}/${PROJECT}"
REMOTE_DIR="/home/${USER}"
RUN_TAG="ivf_load_balance_$(date +%Y%m%d_%H%M%S)"

# 统一使用 file 目录
REMOTE_OUT_DIR="${REMOTE_DIR}/file/${RUN_TAG}"

mkdir -p "${REMOTE_OUT_DIR}"

TOTAL_SLOTS=$(wc -l < "$PBS_NODEFILE")
NODES=$(cat "$PBS_NODEFILE" | sort | uniq)

echo "IVF load-balance run: ${RUN_TAG}" > "${REMOTE_OUT_DIR}/summary.log"
echo "PROJECT=${PROJECT}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "ANN_DATASET=${ANN_DATASET}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "TOTAL_SLOTS=${TOTAL_SLOTS}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "ANN_RUNS=${ANN_RUNS}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "NQUERIES_LIST=${NQUERIES_LIST}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "NPROBE_LIST=${NPROBE_LIST}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "COMBO_LIST=${COMBO_LIST}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "HYBRID_MODE_LIST=${HYBRID_MODE_LIST}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "SCHEDULE_LIST=${SCHEDULE_LIST}" >> "${REMOTE_OUT_DIR}/summary.log"
echo "" >> "${REMOTE_OUT_DIR}/summary.log"

for node in $NODES; do
    scp "${MASTER}:${PROJECT_DIR}/main_hybrid_query" "${node}:${REMOTE_DIR}/main_hybrid_query" 1>&2
done

can_run_combo() {
    np="$1"
    threads="$2"
    need=$((np * threads))
    [ "$need" -le "$TOTAL_SLOTS" ]
}

schedule_flag() {
    if [ "$1" = "dynamic" ]; then
        echo 1
    else
        echo 0
    fi
}

run_case() {
    label="$1"
    exe="$2"
    np="$3"
    threads="$4"
    nqueries="$5"
    nprobe="$6"
    schedule="$7"
    mode="$8"
    outfile="$9"

    if ! can_run_combo "$np" "$threads"; then
        echo "[Skip] ${label}: need $((np * threads)) > slots=${TOTAL_SLOTS}" \
            | tee -a "${REMOTE_OUT_DIR}/summary.log"
        return
    fi

    sched_flag=$(schedule_flag "$schedule")
    echo "[Run] ${label}: np=${np}, threads=${threads}, mode=${mode}, schedule=${schedule}, npb=${nprobe}, nq=${nqueries}" \
        | tee -a "${REMOTE_OUT_DIR}/summary.log"
    {
        echo "label=${label}"
        echo "exe=${exe}"
        echo "np=${np}"
        echo "threads=${threads}"
        echo "mode=${mode}"
        echo "schedule=${schedule}"
        echo "nprobe=${nprobe}"
        echo "nqueries=${nqueries}"
        echo "ANN_RUNS=${ANN_RUNS}"
        echo "------------------------------------------------------------"
        env \
            ANN_SEARCH_THREADS="${threads}" \
            ANN_OPT_SEARCH_THREADS="${threads}" \
            ANN_SEARCH_MODE="${mode}" \
            ANN_NPROBE="${nprobe}" \
            ANN_NQUERIES="${nqueries}" \
            ANN_SEARCH_DYNAMIC="${sched_flag}" \
            ANN_OPT_DYNAMIC="${sched_flag}" \
            ANN_OPT_PREFETCH_AHEAD="${ANN_OPT_PREFETCH_AHEAD}" \
            /usr/local/bin/mpiexec -np "${np}" -machinefile "$PBS_NODEFILE" "${REMOTE_DIR}/${exe}"
    } > "${outfile}" 2>&1
}

for nqueries in $NQUERIES_LIST; do
    for combo in $COMBO_LIST; do
        np=${combo%:*}
        threads=${combo#*:}
        for nprobe in $NPROBE_LIST; do
            for schedule in $SCHEDULE_LIST; do
                for mode in $HYBRID_MODE_LIST; do
                    run_case "load_hybrid_${mode}_${schedule}_np${np}_t${threads}_nq${nqueries}_npb${nprobe}" \
                        "main_hybrid_query" "$np" "$threads" "$nqueries" "$nprobe" "$schedule" "$mode" \
                        "${REMOTE_OUT_DIR}/load_hybrid_${mode}_${schedule}_np${np}_t${threads}_nq${nqueries}_npb${nprobe}.log"
                done
            done
        done
    done
done

echo "[Done] outputs are in ${REMOTE_OUT_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"

# 修正回传目录
scp -r "${REMOTE_DIR}/file/" "${MASTER}:${PROJECT_DIR}/" 2>&1