#!/usr/bin/env bash
# GRPO on live web pages: Qwen3-8B, verl async vLLM rollout, Lexmount cloud
# browser (or local Chromium) behind a NeMo-Gym resources server, WebVoyager
# tasks, LLM-judge binary reward.
#
# Defaults reproduce the validated 60-step run (see README.rst).  Change them
# only if you are not trying to reproduce the reference curve.
#
#   cp ../config.env.example config.env && $EDITOR config.env
#   bash nemo_gym/browser/submit_browser.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_ENV=${CONFIG_ENV:-$SCRIPT_DIR/config.env}
[[ -f "$CONFIG_ENV" ]] && source "$CONFIG_ENV"
[[ -f "$SCRIPT_DIR/secrets.env" ]] && source "$SCRIPT_DIR/secrets.env"

MODEL_PATH=${MODEL_PATH:-/models/Qwen3-8B}
RUNS_ROOT=${RUNS_ROOT:-/workspace/runs}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/workspace/checkpoints}
STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
RUN_DIR=$RUNS_ROOT/$STAMP
CHECKPOINT_DIR=$CHECKPOINT_ROOT/$STAMP

NNODES=${NNODES:-1}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

# GRPO geometry of the validated run: 8 tasks x 8 sampled trajectories = 64
# real browser rollouts per optimizer step, 60 steps.
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
ROLLOUT_N=${ROLLOUT_N:-8}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
TOTAL_STEPS=${TOTAL_STEPS:-60}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-4}
SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:--1}

MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-36864}
MAX_MODEL_LENGTH=${MAX_MODEL_LENGTH:-40960}
MAX_TOOL_RESPONSE_LENGTH=${MAX_TOOL_RESPONSE_LENGTH:-16384}
MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS:-10}
MAX_USER_TURNS=${MAX_USER_TURNS:-10}
ULYSSES_SEQUENCE_PARALLEL_SIZE=${ULYSSES_SEQUENCE_PARALLEL_SIZE:-4}
# 15360 is the 80 GB-proportional value; the validated run used 12288.  Packing
# budget only — it changes throughput, not training semantics.
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-15360}
REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-15360}
ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-15360}
REASONING_PARSER=${REASONING_PARSER:-qwen3}

DATA=${DATA:-$SCRIPT_DIR/data/webvoyager-clean/train.lexbrowser.parquet}
TOOL_CONFIG=${TOOL_CONFIG:-$SCRIPT_DIR/configs/lexbrowser_tools.yaml}

# GRPO with 8 rollouts per prompt only makes sense at this exact geometry: the
# group *is* the baseline, so a mismatched batch silently changes the algorithm.
if [[ "$TRAIN_BATCH_SIZE" -ne 8 || "$ROLLOUT_N" -ne 8 ]]; then
  echo "GRPO geometry must be 8 tasks x 8 rollouts; got ${TRAIN_BATCH_SIZE} x ${ROLLOUT_N}." >&2
  exit 1
fi
if [[ "$PPO_MINI_BATCH_SIZE" -ne "$TRAIN_BATCH_SIZE" ]]; then
  echo "PPO_MINI_BATCH_SIZE must equal the prompt batch (${TRAIN_BATCH_SIZE}); verl multiplies it by rollout.n." >&2
  exit 1
fi

# This directory must be importable AND on PYTHONPATH: `sitecustomize.py` is how
# the verl patches reach Ray worker processes, and `agent_loop`/`resources_server`
# are imported by module name from the tool config.
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/lexbrowser_webvoyager_pkg/src:${PYTHONPATH:-}"
export VERL_PROCESS_GROUP_TIMEOUT_SECONDS=${VERL_PROCESS_GROUP_TIMEOUT_SECONDS:-7200}

mkdir -p "$RUN_DIR/rollouts" "$RUN_DIR/audit" "$CHECKPOINT_DIR"

# Rebuilds tasks.jsonl + parquet from the pinned WebVoyager source and verifies
# every hash in data/webvoyager-clean/MANIFEST.json before training starts.
if [[ ! -f "$DATA" ]]; then
  echo "preparing $DATA"
  python3 "$SCRIPT_DIR/build_data.py" --output-dir "$SCRIPT_DIR/data/webvoyager-clean"
fi

resume_args=()
if [[ -n "${RESUME_FROM_PATH:-}" ]]; then
  resume_args+=(trainer.resume_mode=resume_path "trainer.resume_from_path=$RESUME_FROM_PATH")
fi

python3 -m verl.trainer.main_ppo \
  hydra.run.dir="$RUN_DIR/hydra" \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="['$DATA']" \
  data.val_files="['$DATA']" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.max_prompt_length=4096 \
  data.max_response_length="$MAX_RESPONSE_LENGTH" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  data.tool_config_path="$TOOL_CONFIG" \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=5e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=true \
  actor_rollout_ref.actor.entropy_from_logits_chunk_size=256 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size="$ULYSSES_SEQUENCE_PARALLEL_SIZE" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU" \
  actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size="$ULYSSES_SEQUENCE_PARALLEL_SIZE" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.30 \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LENGTH" \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_parser="$REASONING_PARSER" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU" \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.format=hermes \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_ASSISTANT_TURNS" \
  actor_rollout_ref.rollout.multi_turn.max_user_turns="$MAX_USER_TURNS" \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length="$MAX_TOOL_RESPONSE_LENGTH" \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
  actor_rollout_ref.rollout.agent.default_agent_loop=lexbrowser_tool_agent \
  trainer.nnodes="$NNODES" \
  trainer.n_gpus_per_node="$GPUS_PER_NODE" \
  trainer.total_epochs="$TOTAL_EPOCHS" \
  trainer.total_training_steps="$TOTAL_STEPS" \
  trainer.val_before_train=False \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.logger='["console","tensorboard","file"]' \
  trainer.project_name=nemo_gym_browser \
  trainer.experiment_name="browser_grpo_${NNODES}n_${STAMP}" \
  trainer.rollout_data_dir="$RUN_DIR/rollouts" \
  trainer.default_local_dir="$CHECKPOINT_DIR" \
  "${resume_args[@]}"

# Fails loudly if any GRPO group lost members: an 8x8 batch that silently became
# 8x7 would change the baseline without changing any log line.
python3 "$SCRIPT_DIR/verify_rollout_groups.py" --rollout-dir "$RUN_DIR/rollouts"
