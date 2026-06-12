#!/bin/sh
#PBS -N qsub_ivf_cache_r2
#PBS -e test_ivf_cache_r2.e
#PBS -o test_ivf_cache_r2.o
#PBS -l nodes=2:ppn=8

# Submit with:
#   qsub qsub_ivf_memory_scaling.sh
#
# Build binaries before submitting:
#   sh build_ivf_binaries.sh
#
# Purpose:
#   Three-phase IVF experiment with script-level repeat=2.
#   This version enables ANN_CACHE_INDEX_DIR so the program can reuse cached IVF indices
#   instead of rebuilding the index for every case.

PROJECT=ann
MASTER=master_ubss1

# ==========================================
# 固定参数
# ==========================================
export ANN_DATASET="DEEP100K"
export ANN_DATA_PATH=/anndata/
export ANN_RUNS=3
export ANN_K=50
export ANN_NLIST=1024
export ANN_MAX_ITER=15
export ANN_BUILD_THREADS=4
export ANN_OPT_PREFETCH_AHEAD=0
export ANN_REPORT_SCAN_STATS=1

# 关键修改：
# 你的程序现在会根据这个目录缓存/复用 index，避免每个 case 都重新 build。
# 注意：输出目录使用 files/，所以这里也统一放到 /home/${USER}/files/indices。
REMOTE_DIR="/home/${USER}"
export ANN_CACHE_INDEX_DIR="${REMOTE_DIR}/files/indices"

SCHEDULE="dynamic"
MAX_THREADS_PER_RANK="8"

# 脚本层重复次数：每个 case 独立跑两遍。
# 注意：这不是 ANN_RUNS。最终每个配置会有 2 × ANN_RUNS 次程序内部测量。
EXP_REPEAT_LIST="1 2"

# ==========================================
# Phase 1: batch saturation
# 目标：看 batch 变大后，槽数扩展趋势是否稳定。
# 不测 2 slots。
# ==========================================
PHASE1_NQUERIES_LIST="1000 2000 4000 6000"
PHASE1_NPROBE="64"
PHASE1_ENABLE_PERF="0"

PHASE1_BASELINE_NP_LIST="1 4 8 16"
PHASE1_COMBO_LIST="1:1 2:2 4:2 4:4"

# ==========================================
# Phase 2: memory pressure
# 目标：固定足够大的 batch，用 nprobe 增加扫描量，观察内存压力。
# 不测 nprobe=1024。
# ==========================================
PHASE2_NQUERIES="5000"
PHASE2_NPROBE_LIST="64 128 256 512"
PHASE2_ENABLE_PERF="1"

PHASE2_BASELINE_NP_LIST="8 16"
PHASE2_COMBO_LIST="4:2 4:4 8:2"

# ==========================================
# Phase 3: placement check
# 目标：比较同样槽数下，多 MPI rank vs 少 rank + 多线程。
# 只测最值得对比的两个算法。
# ==========================================
PHASE3_NQUERIES="5000"
PHASE3_NPROBE="256"
PHASE3_ENABLE_PERF="1"

PHASE3_COMBO_LIST="2:4 4:2 4:4 8:2"

# perf 事件：
# 如果机器支持 LLC-loads/LLC-load-misses，可以把下面一行替换成：
# PERF_EVENTS="task-clock,cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses,page-faults,context-switches,cpu-migrations"
PERF_EVENTS="task-clock,cycles,instructions,cache-references,cache-misses,page-faults,context-switches,cpu-migrations"

# ==========================================
# 路径
# ==========================================
PROJECT_DIR="/home/${USER}/${PROJECT}"
RUN_TAG="ivf_scaling_cached_r2_$(date +%Y%m%d_%H%M%S)"

# 关键修改：
# 这里按你的要求使用 files/，不是 file/。
REMOTE_OUT_ROOT="${REMOTE_DIR}/files"
REMOTE_OUT_DIR="${REMOTE_OUT_ROOT}/${RUN_TAG}"
PERF_DIR="${REMOTE_OUT_DIR}/perf"
PERF_WRAPPER="${REMOTE_DIR}/ann_perf_rank_wrapper.sh"
MANIFEST="${REMOTE_OUT_DIR}/manifest.csv"
TIMING="${REMOTE_OUT_DIR}/timing.csv"

mkdir -p "${REMOTE_OUT_DIR}" "${PERF_DIR}" "${ANN_CACHE_INDEX_DIR}"

TOTAL_SLOTS=$(wc -l < "$PBS_NODEFILE")
NODES=$(cat "$PBS_NODEFILE" | sort | uniq)

cat > "${PERF_WRAPPER}" <<'EOF'
#!/bin/sh
label="$1"
perf_dir="$2"
events="$3"
shift 3

rank="${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${MV2_COMM_WORLD_RANK:-${MPI_RANK:-unknown}}}}"
local_rank="${OMPI_COMM_WORLD_LOCAL_RANK:-${PMI_LOCAL_RANK:-${MPI_LOCALRANKID:-unknown}}}"
host=$(hostname)
safe_label=$(printf "%s" "$label" | tr '/ :' '___')
out="${perf_dir}/${safe_label}_${host}_rank${rank}_local${local_rank}.perf.csv"

if command -v perf >/dev/null 2>&1; then
    exec perf stat -x, -o "$out" -e "$events" "$@"
fi

echo "perf_not_found,1" > "$out"
exec "$@"
EOF
chmod +x "${PERF_WRAPPER}"

{
    echo "IVF cached sparse scaling/memory-pressure/placement run: ${RUN_TAG}"
    echo "PROJECT=${PROJECT}"
    echo "PROJECT_DIR=${PROJECT_DIR}"
    echo "TOTAL_SLOTS=${TOTAL_SLOTS}"
    echo "ANN_DATASET=${ANN_DATASET}"
    echo "ANN_DATA_PATH=${ANN_DATA_PATH}"
    echo "ANN_RUNS=${ANN_RUNS}"
    echo "ANN_K=${ANN_K}"
    echo "ANN_NLIST=${ANN_NLIST}"
    echo "ANN_MAX_ITER=${ANN_MAX_ITER}"
    echo "ANN_BUILD_THREADS=${ANN_BUILD_THREADS}"
    echo "ANN_OPT_PREFETCH_AHEAD=${ANN_OPT_PREFETCH_AHEAD}"
    echo "ANN_REPORT_SCAN_STATS=${ANN_REPORT_SCAN_STATS}"
    echo "ANN_CACHE_INDEX_DIR=${ANN_CACHE_INDEX_DIR}"
    echo "SCHEDULE=${SCHEDULE}"
    echo "MAX_THREADS_PER_RANK=${MAX_THREADS_PER_RANK}"
    echo "EXP_REPEAT_LIST=${EXP_REPEAT_LIST}"
    echo "PHASE1_NQUERIES_LIST=${PHASE1_NQUERIES_LIST}"
    echo "PHASE1_NPROBE=${PHASE1_NPROBE}"
    echo "PHASE1_BASELINE_NP_LIST=${PHASE1_BASELINE_NP_LIST}"
    echo "PHASE1_COMBO_LIST=${PHASE1_COMBO_LIST}"
    echo "PHASE1_ENABLE_PERF=${PHASE1_ENABLE_PERF}"
    echo "PHASE2_NQUERIES=${PHASE2_NQUERIES}"
    echo "PHASE2_NPROBE_LIST=${PHASE2_NPROBE_LIST}"
    echo "PHASE2_BASELINE_NP_LIST=${PHASE2_BASELINE_NP_LIST}"
    echo "PHASE2_COMBO_LIST=${PHASE2_COMBO_LIST}"
    echo "PHASE2_ENABLE_PERF=${PHASE2_ENABLE_PERF}"
    echo "PHASE3_NQUERIES=${PHASE3_NQUERIES}"
    echo "PHASE3_NPROBE=${PHASE3_NPROBE}"
    echo "PHASE3_COMBO_LIST=${PHASE3_COMBO_LIST}"
    echo "PHASE3_ENABLE_PERF=${PHASE3_ENABLE_PERF}"
    echo "PERF_EVENTS=${PERF_EVENTS}"
    echo ""
} > "${REMOTE_OUT_DIR}/summary.log"

echo "repeat,phase,algorithm,output_tag,label,exe,np,threads,total_slots,mode,schedule,nqueries,nprobe,perf,cache_dir,outfile" > "${MANIFEST}"
echo "repeat,phase,algorithm,output_tag,label,np,threads,total_slots,nqueries,nprobe,perf,start_epoch,end_epoch,elapsed_sec,status" > "${TIMING}"

# 分发可执行文件和 perf wrapper 到所有节点。
for node in $NODES; do
    scp "${MASTER}:${PROJECT_DIR}/main_query" "${node}:${REMOTE_DIR}/main_query" 1>&2
    scp "${MASTER}:${PROJECT_DIR}/main_hybrid_query" "${node}:${REMOTE_DIR}/main_hybrid_query" 1>&2
    scp "${MASTER}:${PROJECT_DIR}/main_optimized_query" "${node}:${REMOTE_DIR}/main_optimized_query" 1>&2
    scp "${PERF_WRAPPER}" "${node}:${PERF_WRAPPER}" 1>&2

    # 确保每个节点上都有缓存目录。
    ssh "${node}" "mkdir -p ${ANN_CACHE_INDEX_DIR}" 1>&2
done

can_run_combo() {
    np="$1"
    threads="$2"
    need=$((np * threads))
    [ "$need" -le "$TOTAL_SLOTS" ] && [ "$threads" -le "$MAX_THREADS_PER_RANK" ]
}

schedule_flag() {
    if [ "$1" = "dynamic" ]; then
        echo 1
    else
        echo 0
    fi
}

run_mpi_payload() {
    label="$1"
    np="$2"
    exe="$3"
    perf_enabled="$4"

    if [ "$perf_enabled" = "1" ]; then
        /usr/local/bin/mpiexec -np "${np}" -machinefile "$PBS_NODEFILE" \
            "${PERF_WRAPPER}" "${label}" "${PERF_DIR}" "${PERF_EVENTS}" \
            "${REMOTE_DIR}/${exe}"
    else
        /usr/local/bin/mpiexec -np "${np}" -machinefile "$PBS_NODEFILE" \
            "${REMOTE_DIR}/${exe}"
    fi
}

run_mpi_case() {
    repeat_id="$1"
    phase="$2"
    algorithm="$3"
    label="$4"
    exe="$5"
    np="$6"
    threads="$7"
    outfile="$8"
    nqueries="$9"
    nprobe="${10}"
    mode="${11}"
    perf_enabled="${12}"

    total_used=$((np * threads))
    output_tag="r${repeat_id}.${phase}.${algorithm}.np${np}.t${threads}.s${total_used}.nq${nqueries}.npb${nprobe}.${mode}"

    if ! can_run_combo "$np" "$threads"; then
        echo "[Skip][${output_tag}] label=${label}, need=${total_used}, total_slots=${TOTAL_SLOTS}, max_threads=${MAX_THREADS_PER_RANK}" \
            | tee -a "${REMOTE_OUT_DIR}/summary.log"
        echo "${repeat_id},${phase},${algorithm},${output_tag},${label},${np},${threads},${total_used},${nqueries},${nprobe},${perf_enabled},0,0,0,skipped" >> "${TIMING}"
        return
    fi

    sched_flag=$(schedule_flag "$SCHEDULE")

    echo "[Run][${output_tag}] label=${label}, exe=${exe}, np=${np}, threads=${threads}, slots=${total_used}, mode=${mode}, nprobe=${nprobe}, nqueries=${nqueries}, perf=${perf_enabled}, cache=${ANN_CACHE_INDEX_DIR}" \
        | tee -a "${REMOTE_OUT_DIR}/summary.log"

    echo "${repeat_id},${phase},${algorithm},${output_tag},${label},${exe},${np},${threads},${total_used},${mode},${SCHEDULE},${nqueries},${nprobe},${perf_enabled},${ANN_CACHE_INDEX_DIR},${outfile}" >> "${MANIFEST}"

    start_epoch=$(date +%s)
    {
        echo "=== CASE_META_BEGIN ==="
        echo "run_tag=${RUN_TAG}"
        echo "repeat=${repeat_id}"
        echo "phase=${phase}"
        echo "algorithm=${algorithm}"
        echo "output_tag=${output_tag}"
        echo "label=${label}"
        echo "exe=${exe}"
        echo "np=${np}"
        echo "threads=${threads}"
        echo "total_slots=${total_used}"
        echo "mode=${mode}"
        echo "schedule=${SCHEDULE}"
        echo "nprobe=${nprobe}"
        echo "nqueries=${nqueries}"
        echo "ANN_DATASET=${ANN_DATASET}"
        echo "ANN_DATA_PATH=${ANN_DATA_PATH}"
        echo "ANN_RUNS=${ANN_RUNS}"
        echo "ANN_K=${ANN_K}"
        echo "ANN_NLIST=${ANN_NLIST}"
        echo "ANN_MAX_ITER=${ANN_MAX_ITER}"
        echo "ANN_BUILD_THREADS=${ANN_BUILD_THREADS}"
        echo "ANN_CACHE_INDEX_DIR=${ANN_CACHE_INDEX_DIR}"
        echo "ANN_OPT_PREFETCH_AHEAD=${ANN_OPT_PREFETCH_AHEAD}"
        echo "ANN_REPORT_SCAN_STATS=${ANN_REPORT_SCAN_STATS}"
        echo "ENABLE_PERF=${perf_enabled}"
        echo "PERF_EVENTS=${PERF_EVENTS}"
        echo "start_epoch=${start_epoch}"
        echo "=== CASE_META_END ==="
        echo "=== PROGRAM_OUTPUT_BEGIN output_tag=${output_tag} ==="

        ANN_SEARCH_THREADS="${threads}" \
        ANN_OPT_SEARCH_THREADS="${threads}" \
        ANN_SEARCH_MODE="${mode}" \
        ANN_NPROBE="${nprobe}" \
        ANN_NQUERIES="${nqueries}" \
        ANN_SEARCH_DYNAMIC="${sched_flag}" \
        ANN_OPT_DYNAMIC="${sched_flag}" \
        ANN_OPT_PREFETCH_AHEAD="${ANN_OPT_PREFETCH_AHEAD}" \
        ANN_REPORT_SCAN_STATS="${ANN_REPORT_SCAN_STATS}" \
        ANN_CACHE_INDEX_DIR="${ANN_CACHE_INDEX_DIR}" \
            run_mpi_payload "${label}" "${np}" "${exe}" "${perf_enabled}"

        status=$?
        end_epoch=$(date +%s)
        elapsed=$((end_epoch - start_epoch))

        echo "=== PROGRAM_OUTPUT_END output_tag=${output_tag} status=${status} ==="
        echo "=== CASE_TIMING_BEGIN ==="
        echo "end_epoch=${end_epoch}"
        echo "elapsed_sec=${elapsed}"
        echo "exit_status=${status}"
        echo "=== CASE_TIMING_END ==="
    } > "${outfile}" 2>&1

    end_epoch=$(date +%s)
    elapsed=$((end_epoch - start_epoch))

    if [ -z "$status" ]; then
        status=unknown
    fi

    echo "${repeat_id},${phase},${algorithm},${output_tag},${label},${np},${threads},${total_used},${nqueries},${nprobe},${perf_enabled},${start_epoch},${end_epoch},${elapsed},${status}" >> "${TIMING}"

    if [ "$status" != "0" ]; then
        echo "[Warn][${output_tag}] label=${label} exited with status=${status}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
    fi
}

run_baseline_case() {
    repeat_id="$1"
    phase="$2"
    np="$3"
    nqueries="$4"
    nprobe="$5"
    perf_enabled="$6"

    label="r${repeat_id}_${phase}_baseline_np${np}_t1_s${np}_nq${nqueries}_npb${nprobe}"
    outfile="${REMOTE_OUT_DIR}/${label}.log"

    run_mpi_case "${repeat_id}" "${phase}" "baseline" "${label}" \
        "main_query" "${np}" 1 "${outfile}" \
        "${nqueries}" "${nprobe}" "serial" "${perf_enabled}"
}

run_hybrid_group_all3() {
    repeat_id="$1"
    phase="$2"
    combo="$3"
    nqueries="$4"
    nprobe="$5"
    perf_enabled="$6"

    np=${combo%:*}
    threads=${combo#*:}
    slots=$((np * threads))

    label="r${repeat_id}_${phase}_hybrid_query_np${np}_t${threads}_s${slots}_nq${nqueries}_npb${nprobe}"
    run_mpi_case "${repeat_id}" "${phase}" "hybrid_query" "${label}" \
        "main_hybrid_query" "${np}" "${threads}" "${REMOTE_OUT_DIR}/${label}.log" \
        "${nqueries}" "${nprobe}" "query" "${perf_enabled}"

    label="r${repeat_id}_${phase}_hybrid_cluster_batch_np${np}_t${threads}_s${slots}_nq${nqueries}_npb${nprobe}"
    run_mpi_case "${repeat_id}" "${phase}" "hybrid_cluster_batch" "${label}" \
        "main_hybrid_query" "${np}" "${threads}" "${REMOTE_OUT_DIR}/${label}.log" \
        "${nqueries}" "${nprobe}" "cluster_batch" "${perf_enabled}"

    label="r${repeat_id}_${phase}_optimized_query_np${np}_t${threads}_s${slots}_nq${nqueries}_npb${nprobe}"
    run_mpi_case "${repeat_id}" "${phase}" "optimized_query" "${label}" \
        "main_optimized_query" "${np}" "${threads}" "${REMOTE_OUT_DIR}/${label}.log" \
        "${nqueries}" "${nprobe}" "query" "${perf_enabled}"
}

run_phase3_group() {
    repeat_id="$1"
    combo="$2"

    np=${combo%:*}
    threads=${combo#*:}
    slots=$((np * threads))

    label="r${repeat_id}_phase3_place_hybrid_cluster_batch_np${np}_t${threads}_s${slots}_nq${PHASE3_NQUERIES}_npb${PHASE3_NPROBE}"
    run_mpi_case "${repeat_id}" "phase3_place" "hybrid_cluster_batch" "${label}" \
        "main_hybrid_query" "${np}" "${threads}" "${REMOTE_OUT_DIR}/${label}.log" \
        "${PHASE3_NQUERIES}" "${PHASE3_NPROBE}" "cluster_batch" "${PHASE3_ENABLE_PERF}"

    label="r${repeat_id}_phase3_place_optimized_query_np${np}_t${threads}_s${slots}_nq${PHASE3_NQUERIES}_npb${PHASE3_NPROBE}"
    run_mpi_case "${repeat_id}" "phase3_place" "optimized_query" "${label}" \
        "main_optimized_query" "${np}" "${threads}" "${REMOTE_OUT_DIR}/${label}.log" \
        "${PHASE3_NQUERIES}" "${PHASE3_NPROBE}" "query" "${PHASE3_ENABLE_PERF}"
}

run_all_phases_once() {
    repeat_id="$1"

    echo "[Repeat ${repeat_id}] starts" | tee -a "${REMOTE_OUT_DIR}/summary.log"

    # ==========================================
    # Phase 1
    # ==========================================
    echo "[Repeat ${repeat_id}][Phase 1] batch saturation starts" | tee -a "${REMOTE_OUT_DIR}/summary.log"

    for nqueries in $PHASE1_NQUERIES_LIST; do
        for np in $PHASE1_BASELINE_NP_LIST; do
            run_baseline_case "$repeat_id" "phase1_batch" "$np" "$nqueries" "$PHASE1_NPROBE" "$PHASE1_ENABLE_PERF"
        done

        for combo in $PHASE1_COMBO_LIST; do
            run_hybrid_group_all3 "$repeat_id" "phase1_batch" "$combo" "$nqueries" "$PHASE1_NPROBE" "$PHASE1_ENABLE_PERF"
        done
    done

    # ==========================================
    # Phase 2
    # ==========================================
    echo "[Repeat ${repeat_id}][Phase 2] memory pressure starts" | tee -a "${REMOTE_OUT_DIR}/summary.log"

    for nprobe in $PHASE2_NPROBE_LIST; do
        for np in $PHASE2_BASELINE_NP_LIST; do
            run_baseline_case "$repeat_id" "phase2_mem" "$np" "$PHASE2_NQUERIES" "$nprobe" "$PHASE2_ENABLE_PERF"
        done

        for combo in $PHASE2_COMBO_LIST; do
            run_hybrid_group_all3 "$repeat_id" "phase2_mem" "$combo" "$PHASE2_NQUERIES" "$nprobe" "$PHASE2_ENABLE_PERF"
        done
    done

    # ==========================================
    # Phase 3
    # ==========================================
    echo "[Repeat ${repeat_id}][Phase 3] placement check starts" | tee -a "${REMOTE_OUT_DIR}/summary.log"

    for combo in $PHASE3_COMBO_LIST; do
        run_phase3_group "$repeat_id" "$combo"
    done

    echo "[Repeat ${repeat_id}] done" | tee -a "${REMOTE_OUT_DIR}/summary.log"
}

for repeat_id in $EXP_REPEAT_LIST; do
    run_all_phases_once "$repeat_id"
done

echo "[Done] outputs are in ${REMOTE_OUT_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] manifest is ${MANIFEST}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] timing is ${TIMING}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] per-rank perf csv files are in ${PERF_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"
echo "[Done] cached indices are in ${ANN_CACHE_INDEX_DIR}" | tee -a "${REMOTE_OUT_DIR}/summary.log"

# 只同步本次 RUN_TAG，避免把整个 files/ 目录反复拷回。
ssh "${MASTER}" "mkdir -p ${PROJECT_DIR}/files" 1>&2
scp -r "${REMOTE_DIR}/files/${RUN_TAG}" "${MASTER}:${PROJECT_DIR}/files/" 2>&1
