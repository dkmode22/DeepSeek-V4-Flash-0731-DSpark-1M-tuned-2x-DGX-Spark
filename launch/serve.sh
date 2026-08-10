#!/usr/bin/env bash
# DeepSeek-V4-Flash-0731 @ 1M context, TP=2 across two DGX Spark (GB10) units.
#
# Usage:
#   on the WORKER unit first:   ROLE=worker ./serve.sh
#   then on the LEADER unit:    ROLE=leader ./serve.sh
# ~4-5 minutes to serving. The leader binds the OpenAI-compatible API on :8000.
#
# EDIT THESE for your pair:
LEADER_IP="${LEADER_IP:?set LEADER_IP (the leader unit's IP on the NCCL-reachable net)}"
MY_IP="${MY_IP:?set MY_IP (this unit's IP on that same net)}"
IMAGE="${IMAGE:?set IMAGE (your vLLM-DSpark fork image, built for SM121/12.1a)}"
MODEL_DIR="${MODEL_DIR:-/opt/models/deepseek-v4-flash-0731}"
PREP="${PREP:-/opt/v4-prep}"          # holds this repo's patches/ + env + caches
SERVED_NAME="${SERVED_NAME:-deepseek-v4-flash}"
THINKING="${THINKING:-false}"         # serve-time default; per-request
                                      # chat_template_kwargs {"thinking":...} overrides it

ROLE="${ROLE:?set ROLE=leader|worker}"
case "$ROLE" in
  leader) NODE_RANK=0; HEADLESS_FLAG="" ;;
  worker) NODE_RANK=1; HEADLESS_FLAG="--headless" ;;
  *) echo "ROLE must be leader|worker" >&2; exit 2 ;;
esac
CONTAINER="v4-dspark-${ROLE}"

[ -f "$MODEL_DIR/config.json" ] || { echo "ABORT: $MODEL_DIR missing/incomplete." >&2; exit 1; }
for p in dspark_proposer_patched.py llm_base_proposer_patched.py scheduler_patch3.py dspark_patch4.py; do
  [ -f "$PREP/patches/$p" ] || { echo "ABORT: $PREP/patches/$p missing." >&2; exit 1; }
done
mkdir -p "$PREP/vllm-cache" "$PREP/hf-home"

IB_MOUNT=()
[ -d /dev/infiniband ] && IB_MOUNT=(--device /dev/infiniband:/dev/infiniband)

sudo docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

# MULTI-TENANT VARIANT (2026-08-10, README "what fairness costs"): on a lane
# serving mixed traffic, replace the `--max-num-batched-tokens 8192` line below
# with:
#     --max-num-batched-tokens 2560 --long-prefill-token-threshold 2048 \
# Measured on this pair: -5..8% prefill throughput at depth, decode/acceptance/
# needle retrieval unchanged — in exchange, short requests are admitted
# alongside a deep prefill instead of queueing ~17 min behind a 1M one.

# The four patch bind-mounts. Site-packages path assumes the image installs vLLM
# into /opt/env -- adjust SITE if yours differs.
SITE=/opt/env/lib/python3.12/site-packages/vllm
sudo docker run -d --name "$CONTAINER" \
  --network host --ipc host --shm-size 64g --gpus all \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  "${IB_MOUNT[@]}" \
  --env-file "$PREP/common.env" \
  -e VLLM_HOST_IP="$MY_IP" \
  -v /opt/models:/opt/models:ro \
  -v "$PREP:$PREP" \
  -v "$PREP/patches/dspark_proposer_patched.py:$SITE/v1/spec_decode/dspark_proposer.py:ro" \
  -v "$PREP/patches/llm_base_proposer_patched.py:$SITE/v1/spec_decode/llm_base_proposer.py:ro" \
  -v "$PREP/patches/scheduler_patch3.py:$SITE/v1/core/sched/scheduler.py:ro" \
  -v "$PREP/patches/dspark_patch4.py:$SITE/v1/spec_decode/dspark.py:ro" \
  --entrypoint bash \
  "$IMAGE" \
  -lc "export PATH=/opt/env/bin:\$PATH;
       exec /opt/env/bin/vllm serve $MODEL_DIR \
         --served-model-name $SERVED_NAME \
         --host 0.0.0.0 --port 8000 \
         --trust-remote-code \
         --tensor-parallel-size 2 --pipeline-parallel-size 1 \
         --kv-cache-dtype nvfp4_ds_mla \
         --block-size 256 \
         --max-model-len 1048576 \
         --max-num-seqs 24 \
         --max-num-batched-tokens 8192 \
         --compilation-config '{\"cudagraph_capture_sizes\":[2,4,6,12,24,48,72,96,144],\"max_cudagraph_capture_size\":144}' \
         --kv-cache-memory-bytes 24000000000 \
         --gpu-memory-utilization 0.90 \
         --enable-prefix-caching \
         --async-scheduling \
         --enable-chunked-prefill \
         --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\"}' \
         --tokenizer-mode deepseek_v4 \
         --distributed-executor-backend mp \
         --tool-call-parser deepseek_v4 --enable-auto-tool-choice \
         --reasoning-parser deepseek_v4 \
         --default-chat-template-kwargs '{\"thinking\":$THINKING}' \
         --generation-config vllm \
         --enable-flashinfer-autotune \
         --nnodes 2 --node-rank $NODE_RANK --master-addr $LEADER_IP --master-port 29500 \
         $HEADLESS_FLAG"

echo "launched $CONTAINER (rank=$NODE_RANK, 1M context, kv=nvfp4_ds_mla, spec k=5)"
echo "logs: sudo docker logs -f $CONTAINER"
echo "NOTE: spec k=5 requires --max-num-seqs divisible by 6 (24 is)."
echo "Verify after boot: the leader log must show"
echo "  'GPU KV cache size: 3,3xx,xxx tokens' and 'Maximum concurrency ... 3.2x'"
echo "and a completion must return message.reasoning empty/populated per your"
echo "thinking setting (read .reasoning, NOT the deprecated .reasoning_content)."
