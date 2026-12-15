#!/usr/bin/env bash
# Offline example. Pass absolute paths to the first target shard and standalone draft.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
: "${MODEL:?Set MODEL to the first local GGUF shard}"
: "${DRAFT_MODEL:?Set DRAFT_MODEL to a standalone DSpark GGUF with matching embeddings and output head}"
[[ -r $MODEL && -r $DRAFT_MODEL ]] || { echo 'Check model paths' >&2; exit 2; }
source "$here/settings.sh"
server=${SERVER:-"$here/../../build/bin/llama-server"}
[[ -x $server ]] || { echo "Build llama-server or set SERVER to an executable" >&2; exit 2; }
slots=${SLOTS:-1}
ctx=${CTX_PER_SLOT:-278528}
threads=${THREADS:-16}
[[ $slots =~ ^[12]$ ]] || { echo 'Use SLOTS=1 or SLOTS=2' >&2; exit 2; }
batch=${BATCH:-16384}
ubatch=${UBATCH:-2048}
if (( slots == 2 )); then
    export H100_SLOT_GRAPHS=${H100_SLOT_GRAPHS:-2}
    export H100_DECODE_QUANTUM=${H100_DECODE_QUANTUM:-1}
    export HUIHUI_PREFILL_PER_DECODE=${MIXED_PREFILL:-$ubatch}
    export HUIHUI_SHORT_FIRST=${SHORT_FIRST:-1}
    export HUIHUI_DECODE_BURST=${DECODE_BURST:-24}
    [[ $HUIHUI_PREFILL_PER_DECODE =~ ^(0|[1-9][0-9]*)$ && $HUIHUI_SHORT_FIRST =~ ^[01]$ &&
       $HUIHUI_DECODE_BURST =~ ^[1-9][0-9]*$ ]] && (( HUIHUI_DECODE_BURST <= 128 )) ||
        { echo 'Check MIXED_PREFILL, SHORT_FIRST and DECODE_BURST' >&2; exit 2; }
fi
for n in "$ctx" "$threads" "$batch" "$ubatch"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer, got $n" >&2; exit 2; }
done
(( batch >= ubatch )) || { echo "BATCH must be at least UBATCH" >&2; exit 2; }
if [[ -r /sys/fs/cgroup/cpu.max ]]; then
    read -r quota period < /sys/fs/cgroup/cpu.max
    if [[ $quota != max ]] && (( threads * period > quota )); then
        threads=$((quota / period))
        if (( threads < 1 )); then threads=1; fi
    fi
fi
printf 'SM90 slots=%s tokens/slot=%s batch=%s microbatch=%s cpu=%s draft=%s nccl_ctas=%s\n' "$slots" "$ctx" "$batch" "$ubatch" "$threads" "$draft_devices" "$NCCL_MAX_CTAS" >&2
exec "$server" -m "$MODEL" --alias deepseek-v4.1-flash-abliterated --offline --no-webui \
    --device CUDA0,CUDA1,CUDA2,CUDA3 -ngl all --split-mode tensor --tensor-split 1,1,1,1 \
    --load-mode mmap --lazy-mode on --fit off --no-repack --no-warmup \
    -np "$slots" -c "$((ctx*slots))" --no-kv-unified --cont-batching \
    -b "$batch" -ub "$ubatch" -t "$threads" --threads-http 6 -fa on -ctk f16 -ctv f16 \
    --spec-type draft-dspark --spec-draft-model "$DRAFT_MODEL" --spec-draft-device "$draft_devices" \
    --spec-draft-ngl all --spec-draft-n-max 5 --spec-draft-backend-sampling --spec-draft-n-ubatch 256 \
    --cache-prompt --cache-ram "${CACHE_RAM:-32768}" --no-cache-idle-slots \
    --ctx-checkpoints "${CTX_CHECKPOINTS:-72}" --checkpoint-min-step "${CHECKPOINT_STEP:-4096}" \
    --sleep-idle-seconds -1 --timeout 3600 --perf --metrics --host 127.0.0.1 \
    --port "${PORT:-18091}" --cors-origins localhost --verbosity "${VERBOSITY:-3}" "$@"
