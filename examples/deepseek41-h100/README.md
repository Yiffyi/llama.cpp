# DeepSeek V4.1 Flash 1017 on four H100s

This branch targets interactive, text-only inference with four local H100 SXM 80 GB GPUs connected by NVLink. It builds on [ggml-org/llama.cpp at bb22f87](https://github.com/ggml-org/llama.cpp/tree/bb22f878d0093ba2ee34f7bb8d5c1a3feec8b25b). Treat the profile as experimental. Leave the H100 environment variables unset for other hardware or model families.

## Input files

The tested target used the nine UD-Q4_K_XL shards from [Unsloth 1017](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/dfcee0ec8d6b874c6663eca0fc55d90ab32534c8), with the [Huihui patch](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF/tree/73fa239749dfc09e847ea5e1149626d064224d92) applied separately. The patch changes the attention output projections in layers 11 through 28 of shard 9. This repository contains no model weights. Start with the local, ready-to-load GGUF shards. Follow the model publisher's instructions if applying the patch yourself.

The legacy Engram shard has one tensor named `per_layer_token_embd.weight` with 256 columns, 768022850 rows and 264 bytes per row. The loader checks the exact shape, file size, name and original type before using the block-scaled MXFP8 reader. It leaves ordinary E4M3 files alone. No GGUF header is rewritten on disk.

Keep the files on fast local storage. The test system had 512 GiB of RAM and a CPU quota equivalent to 32 cores. Allow about 500 GiB of free local storage for this model and the two drafts. The mapped host table alone takes about 189 GiB of page cache. The profiles assume exclusive access to all four GPUs. They leave little space for other GPU processes.

## Build the server

From the repository root, with CUDA 13, NCCL development files, CMake, Ninja and a compatible C++ compiler installed, run

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90-real -DGGML_CUDA=ON \
  -DGGML_CUDA_NCCL=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON \
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_COMMON=ON -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build --target llama-server -j 12
```

## Prepare the draft once

The original Q8_0 DSpark file from the same Unsloth revision needs a copy of the target's token embedding and output head for this placement. Use Python 3.12 and an existing directory with space for the new 9.38 GB file. The builder reads the inputs without modifying them and refuses to replace an existing output.

```bash
cd examples/deepseek41-h100
weights=/data/UD-Q4_K_XL
drafts=/data/dspark
prefix="$weights/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL"
export MODEL="$prefix-00001-of-00009.gguf"
export DRAFT_MODEL="$drafts/dspark-1017-Q8_0-standalone.gguf"
python3 standalone_draft.py "$drafts/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf" \
  "$prefix-00009-of-00009.gguf" "$DRAFT_MODEL"
sha256sum "$DRAFT_MODEL"
```

The tested draft had SHA-256 `1894bc311f66f248e49eec8130e27583bcb81b937e6e12e809de29ebd5bf0f20`.

## Optional parallel staging

`stage-model.py` copies a single directory of GGUFs using 16 workers and 512 MiB slices by default. On Linux with Python 3.12, point it at a trusted directory containing a `SHA256SUMS` file for the GGUFs. The file uses the standard `sha256sum *.gguf` format with bare filenames. Use separate source and destination directories. The tool atomically replaces a mismatched destination file after verification. Use a dedicated destination.

```bash
# Run from examples/deepseek41-h100.
python3 stage-model.py --source /shared/weights --dest /data/UD-Q4_K_XL -j 16
python3 stage-model.py --source /shared/drafts --dest /data/dspark -j 16
python3 test-stage-model.py
```

On a writable share, add `--index` on the first copy to write `slices.json` next to `SHA256SUMS` after checking the full SHA-256 hashes. Later copies verify each slice against this trusted index and resume incomplete files. A normal restart skips files whose recorded local metadata is unchanged. Add `--verify` for a complete reread. The script does not download files or issue a system-wide sync.

## Serve locally

With `MODEL` and `DRAFT_MODEL` set, run `./serve.sh` for a single slot or `SLOTS=2 ./serve.sh` for occasional parallel requests. Use one server at a time. Override `SERVER` for an out-of-tree build. The wrapper binds to loopback on port 18091 with no authentication. It disables the web UI, network downloads and idle sleep. The first request initializes the compute graphs. On Linux the wrapper warms the mapped host lookup table as the model loads.

By default, each slot has a budget of 278,528 tokens. A 262,144-token input including the template leaves 16,384 positions for output and further history. The server retains the active KV state, uses up to 32 GiB of RAM for displaced prefixes, and can keep up to 72 checkpoints per slot. Checkpoints follow batch boundaries. Reuse depends on identical token prefixes, including tool definitions, system text and reasoning settings. Prefixes are evicted under pressure and lost at shutdown.

```bash
curl -fsS http://127.0.0.1:18091/health
curl -fsS http://127.0.0.1:18091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-abliterated","messages":[{"role":"user","content":"What is 23+19?"}],"reasoning_effort":"none","temperature":0,"max_tokens":32,"cache_prompt":true}'
```

### Single-slot 512K input

To reserve 16,384 more positions beyond a 524,288-token input, stop the other server and run

```bash
SLOTS=1 CTX_PER_SLOT=540672 BATCH=32768 H100_KV_PAD=32768 H100_KV_PAD_TG=1048576 ./serve.sh
```

This configuration uses one slot on all four cards. Keep the microbatch at 2,048 and allow for template tokens in the input count. The larger logical batch can increase the replay cost of edits to earlier messages. In a test on four H100 SXMs, each GPU had about 1.3 GiB or more free after the long chat workloads. Check available memory when changing the context, server revision or device placement.

## Test the MXFP4 unpacker

From the repository root, test both byte orders against all 32-bit inputs and check all 256 E8M0 scale codes. The test uses one GPU and no model files.

```bash
nvcc -std=c++17 -O3 -arch=sm_90 -use_fast_math -Iggml/src -Iggml/include -Iggml/src/ggml-cuda \
    examples/deepseek41-h100/test-fp4.cu -o build/test-fp4
./build/test-fp4
```

Use `-ftz=false` in place of `-use_fast_math` to check the subnormal values as well.

## Test tensor-parallel graph submission

The following test uses four differently scaled identity matrices, changes the token count and inputs, and checks the result of four chained reductions on every pass. It uses the shared libraries built above. Each run should print 55 exact passes. The CPU run covers the generic reduction path.

```bash
export LD_LIBRARY_PATH="$PWD/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
g++ -std=c++17 -O1 -Iggml/include -Iggml/src examples/deepseek41-h100/test-meta.cpp \
    -Lbuild/bin -pthread -lggml -lggml-base -lggml-cpu -o build/test-meta
CUDA_VISIBLE_DEVICES='' ./build/test-meta CPU
GGML_CUDA_ALLREDUCE=nccl H100_SUBMIT=0 ./build/test-meta
GGML_CUDA_ALLREDUCE=nccl H100_SUBMIT=1 ./build/test-meta
```

## Test the CUDA top-k kernels

Configure the build above with `-DLLAMA_BUILD_TESTS=ON` and run from the repository root on an idle GPU. The tests include tied scores, infinities, 512-key selections and 2,048-block selections. Diagnostic mode compares the IDs selected by both GPU paths before the backend test checks against its reference.

```bash
cmake --build build --target test-backend-ops -j 8
H100_TOPK=2 ./build/bin/test-backend-ops test -b CUDA0 -o TOP_K
```

## Tuning for interactive sessions

The default single- and two-slot profiles use a 16,384-token logical batch and a microbatch of 2,048. With two slots, use `BATCH=12288 UBATCH=1536` if you need more memory headroom. Two long prompts arriving together can queue for prefill. The two-slot mode helps keep both conversations resident. A short interactive request can run while a long prompt is loading.

The checkpoint step is a minimum. A 16,384-token batch still produces periodic checkpoints only at batch boundaries. To use finer checkpoints for frequent edits to earlier messages, try `BATCH=4096`. Check the cost of replay with `branches.py`. Increasing the batch size trades device memory and replay granularity for uninterrupted prompt throughput.

By default, `H100_DECODE_CHECKPOINT=512` saves a rollback point after approximately every 512 committed tokens in a long DSpark answer. The actual boundary follows a verification block. A burst of long responses can evict earlier checkpoints. Set the value to zero to disable these extra saves. The prompt cache and its checkpoint budget are still controlled by the regular server options. A change to an earlier token may require replay even if the rendered text looks identical.

`H100_SUBMIT=1` lets the caller and three host threads submit the four device subgraphs in parallel when creating and capturing graphs. Each thread submits work to a different CUDA backend. The caller waits for all submissions before enqueuing a collective. Replays use the original single-threaded submission. Use `H100_SUBMIT=0` to compare. The generic reduction allocates temporary buffers only when needed.

### Repeated chat turns

For trusted local sessions, `H100_BPE_CACHE_MIB=32` keeps up to 32 MiB of raw text and token IDs in host memory per vocabulary, plus container overhead. It retains up to 512 fragments in least-recently-used order. Only complete matching JoyAI BPE fragments of at least 2 KiB are eligible after special-token handling. A single byte difference causes that fragment to be tokenized again. This cache is shared across requests and works independently of `cache_prompt`. Set the variable to zero and restart the process to disable it and clear its contents. Avoid using it on a multi-tenant endpoint.

`H100_SAMPLER_WINDOW=1` initializes the standard text sampler from the longer of its previous-token buffer and repetition penalty window. Active DRY, custom chains, backend sampling and multimodal prompts keep the original replay path. `H100_CHAT_BRANCH=1` skips an extra state backup when a new chat prompt contains the previous reply as byte-identical text with different token boundaries. The actual rollback point still uses token IDs. An edit can require replay from the last matching checkpoint.

### Draft and verification

The wrapper uses `DRAFT_LAYOUT=tensor`. The target divides each routed MXFP4 intermediate dimension into four equal 576-element partitions. The draft runs on the same four GPUs. Its Q8_0 output projection computes 32,320 logits per device. The ranks combine disjoint slices in FP32 before the Markov head and greedy sampling. Keep all four ranks in the same order and use the equal split in the wrapper. `DRAFT_LAYOUT=single` places the standalone draft on CUDA3 and assigns fewer target expert rows to that device. Free memory differs between the layouts.

* `H100_TP_EVENTS` orders the local feature writes and reads on each pair of target and draft streams. `H100_PREINJECT` queues the injection for eligible verification blocks before synchronizing the target. The target retains its normal verification and sampling rules.
* `H100_SHORT_VERIFY=2` keeps two proposals if the third confidence score is below `H100_CONF_CUT` (default 0.60). Otherwise it keeps all five. This applies to the anchor-first greedy DSpark draft with no Markov-context rejection path and zero minimum confidence. Set `H100_SHORT_VERIFY=0` to always request the full block. Changing the block size can change numerical rounding and the generated text.
* `H100_VERIFY_SCHED` keeps separate graphs for short and full blocks. With `H100_DRAFT_SCHED` and `H100_DRAFT_RESERVE`, the proposal graph reserves enough space for one block per slot. The separate injection graph still accepts microbatches of 256 rows.
* `H100_GROUP_GATE` reuses packed MXFP4 rows when several positions select the same expert. `H100_MMQ4` extends fast paths to small verification widths. It can change the reduction order for Q8_0. To compare against the original narrow dispatch set `H100_MMQ4=0`.

`H100_SHORT_GRAPH=1` recognizes both verification widths and the sharded output head. `H100_GRAPH_KEY=1` gives repeated verification subgraphs their own keys in the scheduler arena. Graph changes still trigger the regular pointer, shape and stride checks. `H100_GRAPH_KEEP=120` raises the eviction threshold during continuous activity from 10 seconds to 120 seconds. Evicting a CUDA graph leaves the model's KV cache intact.

For these slot sizes, `H100_KV_PAD_TG=524288` keeps compressed-attention shapes stable through a full conversation. The padded width is capped at the allocated cache capacity. Only batches of up to eight queries use the large bucket. `H100_SKIP_PADDED=1` lets the bounded indexer skip completely masked tiles. Warm up both verification shapes before measuring short requests.

`H100_TAIL_GRAPH=1` reuses the four-token checkpoint tail with a single output row. On two slots, `H100_SLOT_GRAPHS=2` keeps separate target and draft graph allocations for the two KV offsets. Use 1 to separate target graphs only, or 0 to share all allocations. The second slot can incur one-time setup costs on its first use.

When both independent text requests are generating, `H100_DECODE_QUANTUM=1` alternates complete verification steps. This preserves the narrow single-stream kernels and gives each stream a turn roughly every two steps. Set it to zero for the normal combined batch. The separate `DECODE_BURST` controls how often to admit another chunk of a long prompt while one slot is generating.

### Kernel and loading options

The target uses host sampling. `H100_VOCAB` partitions its Q8_0 output head across the four ranks. `H100_DRAFT_IDS` limits the transfer from the separate greedy draft sampler to the selected IDs. `H100_ASYNC_INPUT` queues mirrored input copies on each GPU before synchronizing the split. `H100_SWA_MASK` fills short sliding windows by contiguous position intervals. `H100_VEC8` and `H100_Q8` specialize the narrow Q8_0 verification steps. For debugging, set either Q8_0 switch or the window mask switch to 2 to compare outputs with its original implementation on real requests. Diagnostic runs include extra work and should be timed separately.

On SM90, `H100_MXPP` uses an integer MMA kernel for the model's 32-column MXFP4 expert tiles. `H100_FA` keeps both halves of the compact K/V tensor in shared memory when the two tensors alias. These paths keep the original accumulation order for each eligible grid. Set either switch to 2 to run an in-process byte comparison on selected uncaptured launches. `H100_SIMD` uses AVX512F when available to accelerate the same greedy and top-k checks on the host. For a sampling cross-check, set `H100_VALIDATE_GREEDY=200 H100_PREFILTER_TOP_K=200` and run `python3 measure.py --tag verify chinese sampled`.

The MXFP4 kernels decode four nibbles per register with two signed byte permutations. Each permutation returns the magnitudes for one sign and zero for the other. The conversion preserves both zeros. During prompt processing, the Q8 quantizer interleaves values 16 positions apart so the integer MMA consumes the original nibble order. No change to the weight files is needed.

`H100_MX_J=48` selects wider expert tiles for at least 1,024 tokens on the equal split with 576-wide routed experts. It requires `H100_MX_WIDE=1` and `H100_MX_TRIM=1`. Set it to 32 to disable widening. The experimental value 80 also uses 80 columns for batches of at least 3,072. The default microbatch never uses that tile.

`H100_MX_WIDE` uses aligned 16-byte transfers to stage four MXFP4 blocks at a time. `H100_MX_GATE` groups expert indices and quantizes the shared input once, then combines both routed projections and the clamped SwiGLU for full-K prefill tiles. Set `H100_MX_GATE=2 H100_MXPP=2` to compare selected gate, up and down outputs with the separate operations. Disable both MXFP4 paths with `H100_MX_GATE=0 H100_MXPP=0`.

`H100_GROUP_DOWN` lets up to three positions share a routed expert's 576-wide down projection. A warp interleaves eight output rows and preserves the FP32 shuffle tree. `H100_MX_TRIM` skips unused groups of eight columns in a partially filled prefill tile. Use `H100_MMVQ=2` for the in-process decode comparison. `H100_MX_GATE=2 H100_MXPP=2` checks a sample of the prefill tiles.

`H100_SHARED_MMQ` allows the shared expert's quantized activation to outlive its full-precision input during a fused Q8 projection. `H100_WEIGHTED` rounds each router product before adding it to the six-way FP32 sum during prefill. This keeps changes in scratch allocation from silently switching these reductions. Enabling these options can change generated text relative to an older profile.

`H100_MASK_TILE` uses one causal boundary per query for indexed attention. `H100_INDEX_BOUNDS` also lets the one-stream indexer read those boundaries directly. On a 278,528-token slot with 2,048-token microbatches these options freed about 816 MiB per rank after a long request. `H100_MASK_TILE=2 H100_INDEX_BOUNDS=2` checks row lists, attention masks and index scores against expanded masks. This diagnostic needs extra memory.

`H100_TOPK` selects IDs in one thread block per query for common widths and scans wide radix histograms in parallel. It uses the existing ordered float keys and resolves ties by ascending column ID. `H100_TOPK=2` compares selected sets with the reference radix implementation on uncaptured launches.

`H100_POOL8` takes the maximum of eight scores and pins the latest visible block in the same kernel. For long sequences, `H100_SHORTLIST` sorts the selected 2,048 candidate blocks, scores just their 16,384 keys in block order, then converts the chosen 512 offsets to absolute cache rows. Sorting preserves the tie break by original row ID. Both switches accept a diagnostic value of `2` to check the pooled scores or selected row IDs on the GPU. A mismatch triggers a device trap. Run these checks on a test server with enough memory for both paths.

`H100_SORT` sorts 512 selected row IDs per query directly in integer registers and shared memory. `H100_BLOCK_F32` distributes the three-query mix projection over more blocks and reuses router weights. Set either variable to 2 to run in-process comparisons with the original kernels on uncaptured launches.

`H100_FA64` gathers the original and compressed K/V rows directly into shared memory on 132-SM Hopper GPUs. It applies to 512-wide attention with up to six query positions, 16 local heads and a shared selection mask. Set it to 2 to compare selected outputs byte for byte with the explicit gather and ordinary attention. The shorter attention path leaves both KV caches and the checkpoint format unchanged.

During short-block verification, `H100_PAIR` shares Q8 activation quantization between compatible gate and up projections. `H100_DMOE` specializes the five-token DSpark block with three selected experts. `H100_INPUT_PACK` packs eligible small inputs in a pinned host buffer for each meta backend. `H100_BRIDGE` writes the three mirrored target features into each draft device buffer in the original batch order. For contiguous text, `H100_BRIDGE_WINDOW` retains only the rows consumed by the sliding-window DSpark draft. The 128-token window with a five-token draft uses at most 133 rows per sequence (7.8 MiB). The buffer falls back to full capacity for unsupported batches such as those with shared token rows or interleaved sequences. Set `H100_BRIDGE_WINDOW=0` for the full device buffer (960 MiB per rank for a 16,384-token batch). Set `H100_BRIDGE=0 LLAMA_DFLASH_DEV=0` to use host copies.

`H100_SKIP_CONF` avoids the confidence projection and its host copy for a greedy anchor-first DSpark draft when adaptive verification and the confidence threshold are disabled. The target still verifies all proposals.

`H100_PAR_MIX` runs the next-layer mixing coefficients alongside work using the previous coefficients. `H100_PAR_Q` runs independent query and key/value projections on separate streams. Both are restricted to matching short subgraphs. Set `H100_PAR_MIX=2` or `H100_BRIDGE=2` to compare selected values against the standard paths. `H100_PAR_Q=2` logs the stream boundaries. Use the same prompt and batching configuration when comparing generated output. Changing the batch shape or restoring a checkpoint can change floating-point rounding and the final text.

The Engram table is accessed through a read-only local file mapping. Even after the file is cached, the first request may still pay for page faults in the server process. With enough RAM, `H100_TOUCH_TABLE=16` reads one byte per page with up to 16 workers during model loading. This can add substantial startup time if the file cache is cold. No pages are locked. Set `H100_TOUCH_TABLE=0` to skip the sweep. If the table cannot stay resident, also set `H100_ENGRAM_RESIDENT=0` to restore on-demand row prefetching. Other platforms retain the ordinary loader behavior.

The loader divides large expert tensors into disjoint ranges with four host workers per rank. They copy strided data to temporary contiguous chunks before uploading. Use `H100_LOAD_PACK=2` to compare the first layer's three expert tensors with the mapped source after upload. Set `H100_LOAD_PACK=0 H100_LOAD_DEMAND=0` to restore the original transfer and prefetch behavior. `H100_SCORE_MIB` is a target for one score chunk. It does not limit total device memory. The fast paths are opt-in outside this wrapper.

## Reproduce the HTTP tests

Run from this directory in another shell. The tests send generated prompts, replace active cache entries and save results in `RESULT_DIR` (default `/tmp/huihui-api-results`). Set `PORT` when using a different port. Avoid other traffic during a measurement.

```bash
python3 single.py baseline warm decode3 pp16384 pp65536 pp262144 longprofile status
python3 workload.py mixed-prompts --rounds 2
python3 workload.py sampled-prompts --temperature 0.7
python3 acceptance.py controlled --strict
python3 summary.py "${RESULT_DIR:-/tmp/huihui-api-results}"/{mixed-prompts,sampled-prompts}.json
python3 combined.py chat16 --rounds 2
python3 combined.py chat256 -n 262144 --kinds code
python3 followup.py chat-turns -n 262144 --rounds 24
python3 branches.py forks
python3 budget.py budget
python3 offset.py offsets 3017 11119 19320 26884 34001 44780 57573 66109
python3 effort.py effort
```

* `single.py` measures two short greedy prompts with a forced length of 256 tokens, then cold retrieval requests with 96 generated tokens. The long replay reuses the previous prefix. The three-key check only tests retrieval on these synthetic inputs.
* `followup.py` builds a chat of the requested initial length, appends short turns, changes the ticket ID and checks the replies and prefix reuse. It reports the first-token median, p95 and maximum across the follow-ups.
* `combined.py` times both phases of a single chat request with synthetic Chinese project logs, a natural stop or an output cap, and a cached follow-up. It inspects code syntax without executing generated code. Use `--temperature 0.7` to exercise sampling.
* `acceptance.py` checks four constrained edits by Python syntax-tree comparison and four synthetic record extraction tasks by exact JSON values. It never runs generated code.
* `summary.py` groups sequential results by workload, sampling temperature, reasoning effort and cache state. It sums the server's newly processed prompt tokens and the generation steps, excluding the first token of each response from decode. Use `--pair run1.json run2.json` for hash comparisons on the same ordered workload or `--json` for machine-readable output.
* `python3 edit_answer.py edits --step 512` submits the original token IDs up to three edit points inside a long answer, verifies the project ID and checks the replay length. Omit `--step` to measure the baseline without enforcing an interval.
* Run `python3 cache_paths.py baseline` with host-side caches disabled, then restart with the above cache settings and run `python3 cache_paths.py cached --reference baseline` in the same result directory. This checks token IDs, concurrent tokenization and nine sampler configurations.
* For a real idle interval use `python3 turns.py 262144 idle --idle-seconds 300`. On the two-slot profile run `python3 interleave.py streams --rounds 5` to compare sampled and greedy responses with serial references, including a disconnect on alternate slots. `python3 measure.py --tag pairs stress` times ten pairs of forced-length requests and `python3 measure.py --tag serial serial` runs them one at a time.
* `budget.py` checks the exact output count and agreement with a longer greedy answer for 22 small budgets. `offset.py` exercises cache reuse across unaligned boundaries. `effort.py` inspects the template's reasoning markers.
* `python3 isolation.py isolated` requires two slots. It uses different verification codes in each slot, repeats the equal-length requests with caching, and then switches the two prompts between slots. It flags wrong or missing codes, incorrect lengths, unexpected slot assignment and missed cache hits.
* For two slots, try `python3 latency.py short`, `python3 measure.py --tag concurrent stress mixed full-input` and then `python3 resume.py recovery 262144` on the same server. The last command expects the two long prompts from `full-input` to be cached. The second prompt's server timings may include scheduling delays.

The reported input rate uses newly evaluated tokens. A high cache hit can have a small input rate and a much shorter wait. Check `first` for time to the first streamed output, `text_first` for visible text, `seconds` for end-to-end time, and `draft_n_accepted / draft_n` for speculative acceptance. Throughput depends on the token sequence and the sampling configuration. Changes to batch shape and attention reduction order can alter greedy continuations.
