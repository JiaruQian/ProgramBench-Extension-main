#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/run_programbench_experiments.sh [options]

Runs ProgramBench baseline, ProgramBench-native DIO-style evolution, and
optionally HypoQ active discovery, then evaluates submissions and records
per-task timing.

Options:
  --filter REGEX              Instance id regex. Default: all instances.
  --slice SPEC                Slice after filtering, e.g. 0:5. Default: all.
  --output DIR                Output root. Default: output/benchmark-runs/<timestamp>.
  --model MODEL               Model for baseline mini-swe-agent.
                              Default: openrouter/deepseek/deepseek-v4-pro.
  --evolve-model MODEL        Model for evolve base-style candidates.
                              Default: openrouter/deepseek/deepseek-v4-pro.
  --hypoq                     Run HypoQ in addition to enabled methods.
  --hypoq-model MODEL         Model for HypoQ discovery and final mini-swe-agent.
                              Default: openrouter/deepseek/deepseek-v4-pro.
  --hypoq-query-budget N      HypoQ active query budget. Default: 6.
  --hypoq-hypothesis-count N  HypoQ hypothesis count. Default: 3.
  --hypoq-candidate-command-count N
                              HypoQ candidate command count per round. Default: 8.
  --hypoq-queries-per-round N HypoQ oracle queries per round. Default: 2.
  --hypoq-visible-priors N    Fixed prior commands before active querying. Default: 4.
  --hypoq-timeout N           HypoQ LLM request timeout. Default: 300.
  --hypoq-temperature FLOAT   HypoQ discovery temperature. Default: 0.7.
  --hypoq-max-output-chars N  Max output chars per evidence record. Default: 4000.
  --base-model-class NAME     mini-swe-agent model class for baseline/evolve base runs.
                              Default: auto; openrouter/* uses openrouter,
                              alternative/* uses litellm with OpenAI-compatible API.
  --alternative-base-url URL  Base URL for alternative/* models.
                              Default: http://34.219.48.56:8080/api/v1.
  --alternative-api-key-env ENV
                              API key env var for alternative/* models.
                              Default: ALTERNATIVE_API_KEY.
  --evolve-generator NAME     base runs mini-swe-agent per candidate; cheap uses
                              the old OpenRouter mutator loop. Default: base.
  --evolve-strategy NAME      Base generator strategy: staged, dio-agent-guided,
                              or alphaevolve.
                              Default: staged.
  --iterations N              Evolve iterations per task. Default: 10.
  --islands N                 Evolve islands per task. Default: 3.
  --base-step-limit N         Step limit for single-stage base strategies.
                              AlphaEvolve baseline should use 200.
  --base-stage-iterations CSV Base generator stage iteration counts.
                              Default: 3,3,4.
  --base-stage-step-limits CSV
                              Base generator stage step limits. Default: 100,200,300.
  --docker-cpus N             Docker CPUs. Default: 10.
  --docker-memory SIZE        Docker memory limit for mini-swe-agent containers.
                              Default: 8g.
  --docker-platform PLATFORM  Docker platform, e.g. linux/amd64.
                              Default: auto; on arm64 Docker, uses linux/amd64.
  --branch-retries N          Final eval branch retries. Default: 0.
  --eval-branch-timeout N     Final eval hard timeout per test branch.
                              Default: 900.
  --pull-retries N            Docker image pull retries per image. Default: 3.
  --base-workers N            mini-swe-agent workers. Default: 1.
  --base-config PATH          Extra mini-swe-agent config, repeatable.
  --probe-command CMD         Evolve black-box probe command, repeatable.
  --self-test-command CMD     Inference-time oracle/candidate comparison command,
                              repeatable. Defaults to executable probe commands.
  --evolve-inner-eval         Debug only: evaluate every evolve candidate during inference.
                              Do not use this for benchmark-clean runs.
  --skip-base                 Do not run baseline.
  --skip-evolve               Do not run evolve method.
  --skip-hypoq                Do not run HypoQ method. Default unless --hypoq is set.
  --resume                    Resume evolve from completed candidates in output.
  --resume-from DIR           Resume evolve from another output root.
  --redo                      Re-run even if submission exists.
  -h, --help                  Show this help.

Environment:
  OPENROUTER_API_KEY must be set for openrouter/* models.
  ALTERNATIVE_API_KEY must be set for alternative/* models unless overridden.
  PROGRAMBENCH_BLOB_DIR may point to pre-downloaded eval blobs.

Examples:
  # Smoke run on first task
  scripts/run_programbench_experiments.sh --slice 0:1

  # Full benchmark
  scripts/run_programbench_experiments.sh --output output/full-benchmark

  # Local Mac/Docker override for mini-swe-agent resources
  scripts/run_programbench_experiments.sh --slice 0:1 \
    --base-config output/experiments/mini-swe-local-docker.yaml

  # Explicitly force amd64 images on Apple Silicon
  scripts/run_programbench_experiments.sh --slice 0:1 --docker-platform linux/amd64

  # Run Base + DIO-style evolve + HypoQ on one task
  scripts/run_programbench_experiments.sh --slice 0:1 --hypoq

  # Run only HypoQ
  scripts/run_programbench_hypoq.sh --slice 0:1 --hypoq-query-budget 4
EOF
}

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN=".venv/bin/python"
PROGRAMBENCH_CMD=("${PYTHON_BIN}" -m programbench.cli.main)
MINI_EXTRA_CMD=("${PYTHON_BIN}" -m minisweagent.run.utilities.mini_extra)

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
FILTER_SPEC=""
SLICE_SPEC=""
OUTPUT_ROOT="output/benchmark-runs/${TIMESTAMP}"
BASE_MODEL="openrouter/deepseek/deepseek-v4-pro"
EVOLVE_MODEL="openrouter/deepseek/deepseek-v4-pro"
HYPOQ_MODEL="openrouter/deepseek/deepseek-v4-pro"
BASE_MODEL_CLASS="auto"
ALTERNATIVE_BASE_URL="http://34.219.48.56:8080/api/v1"
ALTERNATIVE_API_KEY_ENV="ALTERNATIVE_API_KEY"
EVOLVE_GENERATOR="base"
EVOLVE_STRATEGY="staged"
ITERATIONS=10
ISLANDS=3
BASE_STEP_LIMIT=200
BASE_STAGE_ITERATIONS="3,3,4"
BASE_STAGE_STEP_LIMITS="100,200,300"
DOCKER_CPUS=10
DOCKER_MEMORY="8g"
DOCKER_PLATFORM="auto"
BRANCH_RETRIES=0
EVAL_BRANCH_TIMEOUT=900
PULL_RETRIES=3
BASE_WORKERS=1
MINI_PROGRAMBENCH_CONFIG=".venv/lib/python3.10/site-packages/minisweagent/config/benchmarks/programbench.yaml"
BASE_CONFIGS=("${MINI_PROGRAMBENCH_CONFIG}")
PROBE_COMMANDS=()
SELF_TEST_COMMANDS=()
EVOLVE_INNER_EVAL=0
SKIP_BASE=0
SKIP_EVOLVE=0
RUN_HYPOQ=0
RESUME=0
RESUME_FROM=""
REDO=0
HYPOQ_QUERY_BUDGET=6
HYPOQ_HYPOTHESIS_COUNT=3
HYPOQ_CANDIDATE_COMMAND_COUNT=8
HYPOQ_QUERIES_PER_ROUND=2
HYPOQ_VISIBLE_PRIORS=4
HYPOQ_TIMEOUT=300
HYPOQ_TEMPERATURE=0.7
HYPOQ_MAX_OUTPUT_CHARS=4000

while [[ $# -gt 0 ]]; do
  case "$1" in
    ""|[[:space:]]*) shift ;;
    --filter) FILTER_SPEC="$2"; shift 2 ;;
    --filter=*) FILTER_SPEC="${1#*=}"; shift ;;
    --slice) SLICE_SPEC="$2"; shift 2 ;;
    --slice=*) SLICE_SPEC="${1#*=}"; shift ;;
    --output|-o) OUTPUT_ROOT="$2"; shift 2 ;;
    --output=*) OUTPUT_ROOT="${1#*=}"; shift ;;
    --model) BASE_MODEL="$2"; shift 2 ;;
    --model=*) BASE_MODEL="${1#*=}"; shift ;;
    --evolve-model) EVOLVE_MODEL="$2"; shift 2 ;;
    --evolve-model=*) EVOLVE_MODEL="${1#*=}"; shift ;;
    --hypoq) RUN_HYPOQ=1; shift ;;
    --hypoq-model) HYPOQ_MODEL="$2"; shift 2 ;;
    --hypoq-model=*) HYPOQ_MODEL="${1#*=}"; shift ;;
    --hypoq-query-budget) HYPOQ_QUERY_BUDGET="$2"; shift 2 ;;
    --hypoq-query-budget=*) HYPOQ_QUERY_BUDGET="${1#*=}"; shift ;;
    --hypoq-hypothesis-count) HYPOQ_HYPOTHESIS_COUNT="$2"; shift 2 ;;
    --hypoq-hypothesis-count=*) HYPOQ_HYPOTHESIS_COUNT="${1#*=}"; shift ;;
    --hypoq-candidate-command-count) HYPOQ_CANDIDATE_COMMAND_COUNT="$2"; shift 2 ;;
    --hypoq-candidate-command-count=*) HYPOQ_CANDIDATE_COMMAND_COUNT="${1#*=}"; shift ;;
    --hypoq-queries-per-round) HYPOQ_QUERIES_PER_ROUND="$2"; shift 2 ;;
    --hypoq-queries-per-round=*) HYPOQ_QUERIES_PER_ROUND="${1#*=}"; shift ;;
    --hypoq-visible-priors) HYPOQ_VISIBLE_PRIORS="$2"; shift 2 ;;
    --hypoq-visible-priors=*) HYPOQ_VISIBLE_PRIORS="${1#*=}"; shift ;;
    --hypoq-timeout) HYPOQ_TIMEOUT="$2"; shift 2 ;;
    --hypoq-timeout=*) HYPOQ_TIMEOUT="${1#*=}"; shift ;;
    --hypoq-temperature) HYPOQ_TEMPERATURE="$2"; shift 2 ;;
    --hypoq-temperature=*) HYPOQ_TEMPERATURE="${1#*=}"; shift ;;
    --hypoq-max-output-chars) HYPOQ_MAX_OUTPUT_CHARS="$2"; shift 2 ;;
    --hypoq-max-output-chars=*) HYPOQ_MAX_OUTPUT_CHARS="${1#*=}"; shift ;;
    --base-model-class) BASE_MODEL_CLASS="$2"; shift 2 ;;
    --base-model-class=*) BASE_MODEL_CLASS="${1#*=}"; shift ;;
    --alternative-base-url) ALTERNATIVE_BASE_URL="$2"; shift 2 ;;
    --alternative-base-url=*) ALTERNATIVE_BASE_URL="${1#*=}"; shift ;;
    --alternative-api-key-env) ALTERNATIVE_API_KEY_ENV="$2"; shift 2 ;;
    --alternative-api-key-env=*) ALTERNATIVE_API_KEY_ENV="${1#*=}"; shift ;;
    --evolve-generator) EVOLVE_GENERATOR="$2"; shift 2 ;;
    --evolve-generator=*) EVOLVE_GENERATOR="${1#*=}"; shift ;;
    --evolve-strategy) EVOLVE_STRATEGY="$2"; shift 2 ;;
    --evolve-strategy=*) EVOLVE_STRATEGY="${1#*=}"; shift ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --iterations=*) ITERATIONS="${1#*=}"; shift ;;
    --islands) ISLANDS="$2"; shift 2 ;;
    --islands=*) ISLANDS="${1#*=}"; shift ;;
    --base-step-limit) BASE_STEP_LIMIT="$2"; shift 2 ;;
    --base-step-limit=*) BASE_STEP_LIMIT="${1#*=}"; shift ;;
    --base-stage-iterations) BASE_STAGE_ITERATIONS="$2"; shift 2 ;;
    --base-stage-iterations=*) BASE_STAGE_ITERATIONS="${1#*=}"; shift ;;
    --base-stage-step-limits) BASE_STAGE_STEP_LIMITS="$2"; shift 2 ;;
    --base-stage-step-limits=*) BASE_STAGE_STEP_LIMITS="${1#*=}"; shift ;;
    --docker-cpus) DOCKER_CPUS="$2"; shift 2 ;;
    --docker-cpus=*) DOCKER_CPUS="${1#*=}"; shift ;;
    --docker-memory) DOCKER_MEMORY="$2"; shift 2 ;;
    --docker-memory=*) DOCKER_MEMORY="${1#*=}"; shift ;;
    --docker-platform) DOCKER_PLATFORM="$2"; shift 2 ;;
    --docker-platform=*) DOCKER_PLATFORM="${1#*=}"; shift ;;
    --branch-retries) BRANCH_RETRIES="$2"; shift 2 ;;
    --branch-retries=*) BRANCH_RETRIES="${1#*=}"; shift ;;
    --eval-branch-timeout) EVAL_BRANCH_TIMEOUT="$2"; shift 2 ;;
    --eval-branch-timeout=*) EVAL_BRANCH_TIMEOUT="${1#*=}"; shift ;;
    --pull-retries) PULL_RETRIES="$2"; shift 2 ;;
    --pull-retries=*) PULL_RETRIES="${1#*=}"; shift ;;
    --base-workers) BASE_WORKERS="$2"; shift 2 ;;
    --base-workers=*) BASE_WORKERS="${1#*=}"; shift ;;
    --base-config) BASE_CONFIGS+=("$2"); shift 2 ;;
    --base-config=*) BASE_CONFIGS+=("${1#*=}"); shift ;;
    --probe-command) PROBE_COMMANDS+=("$2"); shift 2 ;;
    --probe-command=*) PROBE_COMMANDS+=("${1#*=}"); shift ;;
    --self-test-command) SELF_TEST_COMMANDS+=("$2"); shift 2 ;;
    --self-test-command=*) SELF_TEST_COMMANDS+=("${1#*=}"); shift ;;
    --evolve-inner-eval) EVOLVE_INNER_EVAL=1; shift ;;
    --skip-base) SKIP_BASE=1; shift ;;
    --skip-evolve) SKIP_EVOLVE=1; shift ;;
    --skip-hypoq) RUN_HYPOQ=0; shift ;;
    --resume) RESUME=1; shift ;;
    --resume-from) RESUME_FROM="$2"; shift 2 ;;
    --resume-from=*) RESUME_FROM="${1#*=}"; shift ;;
    --redo) REDO=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

requires_openrouter=0
requires_alternative=0
MODELS_TO_CHECK=()
if [[ "${SKIP_BASE}" -eq 0 ]]; then
  MODELS_TO_CHECK+=("${BASE_MODEL}")
fi
if [[ "${SKIP_EVOLVE}" -eq 0 ]]; then
  MODELS_TO_CHECK+=("${EVOLVE_MODEL}")
fi
if [[ "${RUN_HYPOQ}" -eq 1 ]]; then
  MODELS_TO_CHECK+=("${HYPOQ_MODEL}")
fi
for model in "${MODELS_TO_CHECK[@]}"; do
  [[ "${model}" == openrouter/* ]] && requires_openrouter=1
  [[ "${model}" == alternative/* ]] && requires_alternative=1
done

if [[ "${requires_openrouter}" -eq 1 && -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "OPENROUTER_API_KEY is not set" >&2
  exit 1
fi

if [[ "${requires_alternative}" -eq 1 && -z "${!ALTERNATIVE_API_KEY_ENV:-}" ]]; then
  echo "${ALTERNATIVE_API_KEY_ENV} is not set" >&2
  exit 1
fi

if [[ ${#PROBE_COMMANDS[@]} -eq 0 ]]; then
  PROBE_COMMANDS=(
    "find . -maxdepth 2 -type f -not -path './.git/*' -print | sort | head -40"
    "./executable --help || true"
    "./executable -h || true"
    "./executable --version || true"
  )
fi

mkdir -p "${OUTPUT_ROOT}"
TIMING_CSV="${OUTPUT_ROOT}/timing.csv"
SUMMARY_JSONL="${OUTPUT_ROOT}/summary.jsonl"
INSTANCE_LIST="${OUTPUT_ROOT}/instances.txt"
BASE_DIR="${OUTPUT_ROOT}/base-mini-swe"
EVOLVE_DIR="${OUTPUT_ROOT}/evolve-dio"
HYPOQ_DIR="${OUTPUT_ROOT}/evolve-hypoq"
GENERATED_BASE_DOCKER_CONFIG="${OUTPUT_ROOT}/mini-swe-docker-runtime.yaml"

if [[ "${DOCKER_PLATFORM}" == "auto" ]]; then
  DOCKER_SERVER_PLATFORM="$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}' 2>/dev/null || true)"
  if [[ "${DOCKER_SERVER_PLATFORM}" == "linux/arm64" ]]; then
    DOCKER_PLATFORM="linux/amd64"
  else
    DOCKER_PLATFORM=""
  fi
fi

{
  cat <<EOF
environment:
  run_args:
EOF
  if [[ -n "${DOCKER_PLATFORM}" ]]; then
    cat <<EOF
    - "--platform"
    - "${DOCKER_PLATFORM}"
EOF
  fi
  cat <<EOF
    - "--rm"
    - "--network"
    - "none"
    - "--cpus"
    - "${DOCKER_CPUS}"
    - "--memory"
    - "${DOCKER_MEMORY}"
    - "--memory-swap"
    - "${DOCKER_MEMORY}"
    - "--user"
    - "agent"
    - "--cap-drop"
    - "SYS_PTRACE"
EOF
} > "${GENERATED_BASE_DOCKER_CONFIG}"
BASE_CONFIGS+=("${GENERATED_BASE_DOCKER_CONFIG}")

if [[ -n "${DOCKER_PLATFORM}" ]]; then
  export DOCKER_DEFAULT_PLATFORM="${DOCKER_PLATFORM}"
fi

FILTER_SPEC="${FILTER_SPEC}" SLICE_SPEC="${SLICE_SPEC}" "${PYTHON_BIN}" - <<'PY' > "${INSTANCE_LIST}"
import os
from programbench.utils.instance_filters import filter_instances
from programbench.utils.load_data import load_all_instances

for inst in filter_instances(
    load_all_instances(include_tests=False),
    filter_spec=os.environ["FILTER_SPEC"],
    slice_spec=os.environ["SLICE_SPEC"],
):
    print(inst["instance_id"])
PY

if [[ ! -s "${INSTANCE_LIST}" ]]; then
  echo "No instances selected" >&2
  exit 1
fi

if [[ ! -f "${TIMING_CSV}" ]]; then
  echo "method,instance,inference_seconds,eval_seconds,total_seconds,score,exit_code,run_dir,eval_json" > "${TIMING_CSV}"
fi

json_summary() {
  local method="$1" instance="$2" infer="$3" eval_s="$4" total="$5" score="$6" code="$7" run_dir="$8" eval_json="$9"
  METHOD="$method" INSTANCE="$instance" INFER="$infer" EVAL_S="$eval_s" TOTAL="$total" SCORE="$score" CODE="$code" RUN_DIR="$run_dir" EVAL_JSON="$eval_json" \
    "${PYTHON_BIN}" - <<'PY' >> "${SUMMARY_JSONL}"
import json, os, time
print(json.dumps({
    "timestamp": time.time(),
    "method": os.environ["METHOD"],
    "instance": os.environ["INSTANCE"],
    "inference_seconds": float(os.environ["INFER"]),
    "eval_seconds": float(os.environ["EVAL_S"]),
    "total_seconds": float(os.environ["TOTAL"]),
    "score": None if os.environ["SCORE"] == "" else float(os.environ["SCORE"]),
    "exit_code": int(os.environ["CODE"]),
    "run_dir": os.environ["RUN_DIR"],
    "eval_json": os.environ["EVAL_JSON"],
}))
PY
}

score_from_eval() {
  local eval_json="$1"
  if [[ ! -f "${eval_json}" ]]; then
    echo ""
    return
  fi
  EVAL_JSON="${eval_json}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path
from programbench.eval.eval import EvaluationResult
print(EvaluationResult.model_validate_json(Path(os.environ["EVAL_JSON"]).read_text()).score)
PY
}

image_name_from_instance() {
  local instance="$1"
  echo "programbench/${instance//__/_1776_}"
}

mini_model_args() {
  local model="$1"
  local model_class="${BASE_MODEL_CLASS}"
  if [[ "${model_class}" == "auto" && "${model}" == openrouter/* ]]; then
    printf '%s\0' --model "${model#openrouter/}" --model-class openrouter
  elif [[ "${model_class}" == "auto" && "${model}" == alternative/* ]]; then
    printf '%s\0' --model "openai/${model#alternative/}" --model-class litellm
  elif [[ "${model_class}" == "auto" ]]; then
    printf '%s\0' --model "${model}"
  else
    printf '%s\0' --model "${model}" --model-class "${model_class}"
  fi
}

llm_env_args() {
  local model="$1"
  if [[ "${model}" == alternative/* ]]; then
    printf '%s\0' env OPENAI_API_KEY="${!ALTERNATIVE_API_KEY_ENV}" OPENAI_API_BASE="${ALTERNATIVE_BASE_URL}"
  else
    printf '%s\0' env OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-}"
  fi
}

docker_pull_with_retries() {
  local image="$1"
  local attempt=1
  local cmd=(docker pull)
  if [[ -n "${DOCKER_PLATFORM}" ]]; then
    cmd+=(--platform "${DOCKER_PLATFORM}")
  fi
  cmd+=("${image}")
  while (( attempt <= PULL_RETRIES )); do
    echo "[docker] pull ${image} (${attempt}/${PULL_RETRIES})"
    if "${cmd[@]}"; then
      return 0
    fi
    attempt=$((attempt + 1))
    sleep 10
  done
  return 1
}

prepare_images() {
  local instance="$1"
  local image
  image="$(image_name_from_instance "${instance}")"
  docker_pull_with_retries "${image}:task_cleanroom"
  docker_pull_with_retries "${image}:task"
}

run_eval_one() {
  local run_dir="$1" instance="$2"
  "${PROGRAMBENCH_CMD[@]}" eval "${run_dir}" \
    --filter "^${instance}$" \
    --force \
    --workers 1 \
    --branch-workers 1 \
    --docker-cpus "${DOCKER_CPUS}" \
    --branch-retries "${BRANCH_RETRIES}" \
    --branch-timeout "${EVAL_BRANCH_TIMEOUT}"
}

run_base_one() {
  local instance="$1"
  local run_dir="${BASE_DIR}"
  local instance_dir="${run_dir}/${instance}"
  local eval_json="${instance_dir}/${instance}.eval.json"

  if [[ "${REDO}" -eq 0 && -f "${instance_dir}/submission.tar.gz" && -f "${eval_json}" ]]; then
    echo "[base] skip existing ${instance}"
    return
  fi

  local start infer_end eval_end code=0
  start="$(date +%s)"
  local cmd=("${MINI_EXTRA_CMD[@]}" programbench
    --filter "^${instance}$"
    --output "${run_dir}"
    --workers "${BASE_WORKERS}"
    --redo-existing
  )
  while IFS= read -r -d '' arg; do
    cmd+=("${arg}")
  done < <(mini_model_args "${BASE_MODEL}")
  if (( ${#BASE_CONFIGS[@]} )); then
    for cfg in "${BASE_CONFIGS[@]}"; do
      cmd+=(-c "${cfg}")
    done
  fi

  echo "[base] inference ${instance}"
  local env_cmd=()
  while IFS= read -r -d '' arg; do
    env_cmd+=("${arg}")
  done < <(llm_env_args "${BASE_MODEL}")
  MSWEA_COST_TRACKING=ignore_errors "${env_cmd[@]}" "${cmd[@]}" || code=$?
  infer_end="$(date +%s)"

  if [[ "${code}" -eq 0 && ! -f "${instance_dir}/submission.tar.gz" ]]; then
    echo "[base] missing submission for ${instance}" >&2
    code=126
  fi
  if [[ "${code}" -eq 0 ]]; then
    echo "[base] eval ${instance}"
    run_eval_one "${run_dir}" "${instance}" || code=$?
  fi
  eval_end="$(date +%s)"

  local infer=$((infer_end - start))
  local eval_s=$((eval_end - infer_end))
  local total=$((eval_end - start))
  local score
  score="$(score_from_eval "${eval_json}")"
  echo "base,${instance},${infer},${eval_s},${total},${score},${code},${run_dir},${eval_json}" >> "${TIMING_CSV}"
  json_summary base "${instance}" "${infer}" "${eval_s}" "${total}" "${score}" "${code}" "${run_dir}" "${eval_json}"
}

run_evolve_one() {
  local instance="$1"
  local run_dir="${EVOLVE_DIR}"
  local instance_dir="${run_dir}/${instance}"
  local eval_json="${instance_dir}/${instance}.eval.json"

  if [[ "${REDO}" -eq 0 && -f "${instance_dir}/submission.tar.gz" && -f "${eval_json}" ]]; then
    echo "[evolve] skip existing ${instance}"
    return
  fi

  local start infer_end eval_end code=0
  start="$(date +%s)"
  local cmd=("${PROGRAMBENCH_CMD[@]}" evolve run "${instance}"
    --iterations "${ITERATIONS}"
    --islands "${ISLANDS}"
    --candidate-generator "${EVOLVE_GENERATOR}"
    --base-strategy "${EVOLVE_STRATEGY}"
    --base-model "${EVOLVE_MODEL}"
    --base-model-class "${BASE_MODEL_CLASS}"
    --alternative-base-url "${ALTERNATIVE_BASE_URL}"
    --alternative-api-key-env "${ALTERNATIVE_API_KEY_ENV}"
    --base-workers "${BASE_WORKERS}"
    --base-step-limit "${BASE_STEP_LIMIT}"
    --base-stage-iterations "${BASE_STAGE_ITERATIONS}"
    --base-stage-step-limits "${BASE_STAGE_STEP_LIMITS}"
    --image-tag task
    --probe-image-tag task_cleanroom
    --docker-cpus "${DOCKER_CPUS}"
    --branch-retries "${BRANCH_RETRIES}"
    --output-dir "${run_dir}"
  )
  if [[ "${EVOLVE_GENERATOR}" == "cheap" ]]; then
    local mutation_command
    mutation_command="${ROOT_DIR}/.venv/bin/python -m programbench.cli.main evolve openrouter mutate"
    mutation_command+=" --model ${EVOLVE_MODEL}"
    mutation_command+=" --alternative-base-url ${ALTERNATIVE_BASE_URL}"
    mutation_command+=" --api-key-env ${ALTERNATIVE_API_KEY_ENV}"
    cmd+=(--mutation-command "${mutation_command}")
  fi
  if (( ${#BASE_CONFIGS[@]} )); then
    for cfg in "${BASE_CONFIGS[@]}"; do
      cmd+=(--base-config "${cfg}")
    done
  fi
  if (( ${#PROBE_COMMANDS[@]} )); then
    for probe in "${PROBE_COMMANDS[@]}"; do
      cmd+=(--probe-command "${probe}")
    done
  fi
  if (( ${#SELF_TEST_COMMANDS[@]} )); then
    for self_test in "${SELF_TEST_COMMANDS[@]}"; do
      cmd+=(--self-test-command "${self_test}")
    done
  fi
  if [[ "${EVOLVE_INNER_EVAL}" -eq 1 ]]; then
    cmd+=(--evaluate)
  fi
  if [[ "${RESUME}" -eq 1 ]]; then
    cmd+=(--resume)
  fi
  if [[ -n "${RESUME_FROM}" ]]; then
    cmd+=(--resume-from "${RESUME_FROM}/evolve-dio")
  fi

  echo "[evolve] inference ${instance}"
  local env_cmd=()
  while IFS= read -r -d '' arg; do
    env_cmd+=("${arg}")
  done < <(llm_env_args "${EVOLVE_MODEL}")
  "${env_cmd[@]}" "${cmd[@]}" || code=$?
  infer_end="$(date +%s)"

  if [[ "${code}" -eq 0 && ! -f "${instance_dir}/submission.tar.gz" ]]; then
    echo "[evolve] missing submission for ${instance}" >&2
    code=126
  fi
  if [[ "${code}" -eq 0 ]]; then
    echo "[evolve] eval ${instance}"
    run_eval_one "${run_dir}" "${instance}" || code=$?
  fi
  eval_end="$(date +%s)"

  local infer=$((infer_end - start))
  local eval_s=$((eval_end - infer_end))
  local total=$((eval_end - start))
  local score
  score="$(score_from_eval "${eval_json}")"
  echo "evolve,${instance},${infer},${eval_s},${total},${score},${code},${run_dir},${eval_json}" >> "${TIMING_CSV}"
  json_summary evolve "${instance}" "${infer}" "${eval_s}" "${total}" "${score}" "${code}" "${run_dir}" "${eval_json}"
}

run_hypoq_one() {
  local instance="$1"
  local run_dir="${HYPOQ_DIR}"
  local instance_dir="${run_dir}/${instance}"
  local eval_json="${instance_dir}/${instance}.eval.json"

  if [[ "${REDO}" -eq 0 && -f "${instance_dir}/submission.tar.gz" && -f "${eval_json}" ]]; then
    echo "[hypoq] skip existing ${instance}"
    return
  fi

  local start infer_end eval_end code=0
  start="$(date +%s)"
  local cmd=("${PROGRAMBENCH_CMD[@]}" evolve run "${instance}"
    --iterations 1
    --islands 1
    --candidate-generator hypoq
    --base-model "${HYPOQ_MODEL}"
    --base-model-class "${BASE_MODEL_CLASS}"
    --alternative-base-url "${ALTERNATIVE_BASE_URL}"
    --alternative-api-key-env "${ALTERNATIVE_API_KEY_ENV}"
    --base-workers "${BASE_WORKERS}"
    --base-step-limit "${BASE_STEP_LIMIT}"
    --hypoq-query-budget "${HYPOQ_QUERY_BUDGET}"
    --hypoq-hypothesis-count "${HYPOQ_HYPOTHESIS_COUNT}"
    --hypoq-candidate-command-count "${HYPOQ_CANDIDATE_COMMAND_COUNT}"
    --hypoq-queries-per-round "${HYPOQ_QUERIES_PER_ROUND}"
    --hypoq-visible-priors "${HYPOQ_VISIBLE_PRIORS}"
    --hypoq-timeout "${HYPOQ_TIMEOUT}"
    --hypoq-temperature "${HYPOQ_TEMPERATURE}"
    --hypoq-max-output-chars "${HYPOQ_MAX_OUTPUT_CHARS}"
    --image-tag task
    --probe-image-tag task_cleanroom
    --docker-cpus "${DOCKER_CPUS}"
    --branch-retries "${BRANCH_RETRIES}"
    --output-dir "${run_dir}"
  )
  if (( ${#BASE_CONFIGS[@]} )); then
    for cfg in "${BASE_CONFIGS[@]}"; do
      cmd+=(--base-config "${cfg}")
    done
  fi
  if [[ "${RESUME}" -eq 1 ]]; then
    cmd+=(--resume)
  fi
  if [[ -n "${RESUME_FROM}" ]]; then
    cmd+=(--resume-from "${RESUME_FROM}/evolve-hypoq")
  fi

  echo "[hypoq] inference ${instance}"
  local env_cmd=()
  while IFS= read -r -d '' arg; do
    env_cmd+=("${arg}")
  done < <(llm_env_args "${HYPOQ_MODEL}")
  "${env_cmd[@]}" "${cmd[@]}" || code=$?
  infer_end="$(date +%s)"

  if [[ "${code}" -eq 0 && ! -f "${instance_dir}/submission.tar.gz" ]]; then
    echo "[hypoq] missing submission for ${instance}" >&2
    code=126
  fi
  if [[ "${code}" -eq 0 ]]; then
    echo "[hypoq] eval ${instance}"
    run_eval_one "${run_dir}" "${instance}" || code=$?
  fi
  eval_end="$(date +%s)"

  local infer=$((infer_end - start))
  local eval_s=$((eval_end - infer_end))
  local total=$((eval_end - start))
  local score
  score="$(score_from_eval "${eval_json}")"
  echo "hypoq,${instance},${infer},${eval_s},${total},${score},${code},${run_dir},${eval_json}" >> "${TIMING_CSV}"
  json_summary hypoq "${instance}" "${infer}" "${eval_s}" "${total}" "${score}" "${code}" "${run_dir}" "${eval_json}"
}

echo "Selected $(wc -l < "${INSTANCE_LIST}") instance(s)."
echo "Output root: ${OUTPUT_ROOT}"
echo "Timing CSV: ${TIMING_CSV}"
if [[ -n "${DOCKER_PLATFORM}" ]]; then
  echo "Docker platform: ${DOCKER_PLATFORM}"
fi

while IFS= read -r instance; do
  [[ -z "${instance}" ]] && continue
  echo "=== ${instance} ==="
  if ! prepare_images "${instance}"; then
    echo "[docker] failed to pull required images for ${instance}" >&2
    if [[ "${SKIP_BASE}" -eq 0 ]]; then
      echo "base,${instance},0,0,0,,125,${BASE_DIR},${BASE_DIR}/${instance}/${instance}.eval.json" >> "${TIMING_CSV}"
      json_summary base "${instance}" 0 0 0 "" 125 "${BASE_DIR}" "${BASE_DIR}/${instance}/${instance}.eval.json"
    fi
    if [[ "${SKIP_EVOLVE}" -eq 0 ]]; then
      echo "evolve,${instance},0,0,0,,125,${EVOLVE_DIR},${EVOLVE_DIR}/${instance}/${instance}.eval.json" >> "${TIMING_CSV}"
      json_summary evolve "${instance}" 0 0 0 "" 125 "${EVOLVE_DIR}" "${EVOLVE_DIR}/${instance}/${instance}.eval.json"
    fi
    if [[ "${RUN_HYPOQ}" -eq 1 ]]; then
      echo "hypoq,${instance},0,0,0,,125,${HYPOQ_DIR},${HYPOQ_DIR}/${instance}/${instance}.eval.json" >> "${TIMING_CSV}"
      json_summary hypoq "${instance}" 0 0 0 "" 125 "${HYPOQ_DIR}" "${HYPOQ_DIR}/${instance}/${instance}.eval.json"
    fi
    continue
  fi
  if [[ "${SKIP_BASE}" -eq 0 ]]; then
    run_base_one "${instance}"
  fi
  if [[ "${SKIP_EVOLVE}" -eq 0 ]]; then
    run_evolve_one "${instance}"
  fi
  if [[ "${RUN_HYPOQ}" -eq 1 ]]; then
    run_hypoq_one "${instance}"
  fi
done < "${INSTANCE_LIST}"

echo "Done."
echo "Timing CSV: ${TIMING_CSV}"
echo "Summary JSONL: ${SUMMARY_JSONL}"
