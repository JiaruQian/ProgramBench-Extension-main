from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import shlex
import subprocess
import tarfile
import tempfile
import urllib.error
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

from programbench.constants import DOCKER_EXECUTABLE, WORKSPACE_DIR
from programbench.container import ContainerEnvironment
from programbench.eval.eval import Evaluator
from programbench.evolve.hypoq import HypoQConfig, HypoQSummary, run_hypoq_discovery
from programbench.evolve.llm_providers import chat_completion, provider_env, resolve_provider
from programbench.utils.blob_store import get_blob_dir
from programbench.utils.load_data import (
    get_active_branches,
    get_ignored_branches,
    get_ignored_tests,
    load_all_instances,
)


@dataclass
class EvolutionConfig:
    instance_id: str
    output_dir: Path = Path("output/evolve")
    iterations: int = 10
    islands: int = 3
    candidate_generator: str = "base"
    base_strategy: str = "staged"
    base_command: str = ".venv/bin/python -m minisweagent.run.utilities.mini_extra programbench"
    base_model: str = "openrouter/deepseek/deepseek-v4-pro"
    base_model_class: str = "auto"
    alternative_base_url: str = "http://34.219.48.56:8080/api/v1"
    alternative_api_key_env: str = "ALTERNATIVE_API_KEY"
    base_configs: list[Path] = field(default_factory=list)
    base_workers: int = 1
    base_step_limit: int = 200
    base_stage_iterations: str = "3,3,4"
    base_stage_step_limits: str = "100,200,300"
    mutation_command: str = ""
    probe_commands: list[str] = field(default_factory=list)
    self_test_commands: list[str] = field(default_factory=list)
    max_self_tests: int = 20
    coverage_target: int = 20
    evaluate: bool = False
    image_tag: str = "task"
    probe_image_tag: str = "task_cleanroom"
    docker_cpus: int = 10
    branch_retries: int = 0
    seed: int = 42
    resume: bool = False
    resume_from: Path | None = None
    hypoq_query_budget: int = 6
    hypoq_hypothesis_count: int = 3
    hypoq_candidate_command_count: int = 8
    hypoq_queries_per_round: int = 2
    hypoq_visible_priors: int = 4
    hypoq_timeout: int = 300
    hypoq_temperature: float = 0.7
    hypoq_max_output_chars: int = 4000


@dataclass
class Candidate:
    id: str
    island: int
    project_dir: Path
    submission: Path | None = None
    trajectory: Path | None = None
    parent_id: str | None = None
    generation: int = 0
    metrics: dict[str, float | int | str] = field(default_factory=dict)

    @property
    def score(self) -> float:
        value = self.metrics.get("selection_score", self.metrics.get("combined_score", 0.0))
        return value if isinstance(value, float | int) else 0.0


@dataclass
class EvolutionResult:
    best_id: str
    best_score: float
    submission: Path


def _instance(instance_id: str) -> dict:
    return {i["instance_id"]: i for i in load_all_instances()}[instance_id]


def _seed_project(path: Path, inst: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "compile.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cat > executable <<'EOF'\n"
        "#!/usr/bin/env bash\n"
        f"echo 'ProgramBench candidate for {inst['instance_id']}'\n"
        "EOF\n"
        "chmod +x executable\n"
    )
    (path / "NOTES.md").write_text(
        f"# {inst['instance_id']}\n\n"
        "This candidate is a ProgramBench project submission. Replace it with a real reimplementation.\n"
    )


def _copy_project(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, symlinks=True)


def _make_submission(project_dir: Path, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as tar:
        for path in sorted(project_dir.rglob("*")):
            relative = path.relative_to(project_dir)
            if ".git" in relative.parts or relative.name in {"executable", "executable.bak"}:
                continue
            tar.add(path, arcname=path.relative_to(project_dir))
    return output


def _extract_submission(submission: Path, project_dir: Path) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(submission) as tar:
        tar.extractall(project_dir)


def _write_observations(config: EvolutionConfig, inst: dict, project_dir: Path) -> None:
    if not config.probe_commands:
        return

    env = ContainerEnvironment(
        image=f"{inst['image_name']}:{config.probe_image_tag}",
        cwd=WORKSPACE_DIR,
        executable=DOCKER_EXECUTABLE,
        timeout=60,
        cpus=config.docker_cpus,
    )
    try:
        observations = [
            {
                "command": command,
                **env.execute(command, timeout=60),
            }
            for command in config.probe_commands
        ]
    finally:
        env.cleanup()

    metadata_dir = project_dir / ".programbench"
    metadata_dir.mkdir(exist_ok=True)
    (metadata_dir / "observations.json").write_text(json.dumps(observations, indent=2))


def _candidate_self_test_commands(config: EvolutionConfig, project_dir: Path) -> list[str]:
    commands = list(config.self_test_commands)
    path = project_dir / ".programbench" / "self_test_commands.txt"
    if path.exists():
        commands.extend(
            line.strip()
            for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        )
    if not commands:
        commands = [command for command in config.probe_commands if "./executable" in command]
    return commands[: config.max_self_tests]


def _coverage_weight(config: EvolutionConfig, total: int) -> float:
    if config.coverage_target <= 1:
        return 1.0
    return min(1.0, math.log(1 + total) / math.log(1 + config.coverage_target))


def _run_cleanroom_commands(inst: dict, config: EvolutionConfig, commands: list[str]) -> list[dict]:
    env = ContainerEnvironment(
        image=f"{inst['image_name']}:{config.probe_image_tag}",
        cwd=WORKSPACE_DIR,
        executable=DOCKER_EXECUTABLE,
        timeout=60,
        cpus=config.docker_cpus,
    )
    try:
        return [{"command": command, **env.execute(command, timeout=60)} for command in commands]
    finally:
        env.cleanup()


def _run_candidate_commands(
    inst: dict, config: EvolutionConfig, project_dir: Path, commands: list[str]
) -> tuple[bool, str, list[dict]]:
    env = ContainerEnvironment(
        image=f"{inst['image_name']}:{config.probe_image_tag}",
        cwd=WORKSPACE_DIR,
        executable=DOCKER_EXECUTABLE,
        timeout=60,
        cpus=config.docker_cpus,
    )
    try:
        env.execute("rm -rf /tmp/programbench_candidate && mkdir -p /tmp/programbench_candidate", timeout=60)
        with tempfile.TemporaryDirectory() as temp:
            filtered_project = Path(temp) / "project"
            shutil.copytree(
                project_dir,
                filtered_project,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git", "executable", "executable.bak"),
            )
            env.copy_in(filtered_project, "/tmp/programbench_candidate")
        compile_result = env.execute(
            "cd /tmp/programbench_candidate && chmod +x ./compile.sh && ./compile.sh", timeout=900
        )
        if compile_result["returncode"] != 0:
            return False, compile_result["output"], []
        return True, compile_result["output"], [
            {
                "command": command,
                **env.execute(
                    f"cd /tmp/programbench_candidate && "
                    f"{command.replace('/workspace/executable', '/tmp/programbench_candidate/executable')}",
                    timeout=60,
                ),
            }
            for command in commands
        ]
    finally:
        env.cleanup()


def _self_score(
    config: EvolutionConfig, inst: dict, project_dir: Path
) -> tuple[float, dict[str, float | int | str]]:
    commands = _candidate_self_test_commands(config, project_dir)
    if not commands:
        return 0.0, {"combined_score": 0.0, "accuracy": 0.0, "total": 0, "status": "no_self_tests"}

    expected = _run_cleanroom_commands(inst, config, commands)
    try:
        compiled, compile_output, actual = _run_candidate_commands(inst, config, project_dir, commands)
    except Exception as error:
        metadata_dir = project_dir / ".programbench"
        metadata_dir.mkdir(exist_ok=True)
        metrics: dict[str, float | int | str] = {
            "combined_score": 0.0,
            "accuracy": 0.0,
            "coverage_weight": _coverage_weight(config, len(commands)),
            "resolved": 0,
            "total": len(commands),
            "status": "score_failed",
            "error_type": type(error).__name__,
            "error": _truncate(str(error), 2000),
        }
        (metadata_dir / "self_tests.json").write_text(
            json.dumps(
                {
                    "commands": commands,
                    "compiled": False,
                    "compile_output": "",
                    "expected": expected,
                    "actual": [],
                    "matches": 0,
                    "total": len(commands),
                    "accuracy": 0.0,
                    "coverage_weight": metrics["coverage_weight"],
                    "combined_score": 0.0,
                    "scoring_error": metrics["error"],
                    "scoring_error_type": metrics["error_type"],
                },
                indent=2,
            )
        )
        return 0.0, metrics

    matches = sum(
        e["returncode"] == a["returncode"]
        and e["output"] == a["output"]
        and e["exception_info"] == a["exception_info"]
        for e, a in zip(expected, actual)
    )
    accuracy = matches / len(commands) if compiled else 0.0
    coverage_weight = _coverage_weight(config, len(commands))
    combined_score = accuracy * coverage_weight
    metadata_dir = project_dir / ".programbench"
    metadata_dir.mkdir(exist_ok=True)
    (metadata_dir / "self_tests.json").write_text(
        json.dumps(
            {
                "commands": commands,
                "compiled": compiled,
                "compile_output": compile_output,
                "expected": expected,
                "actual": actual,
                "matches": matches,
                "total": len(commands),
                "accuracy": accuracy,
                "coverage_weight": coverage_weight,
                "combined_score": combined_score,
            },
            indent=2,
        )
    )
    return combined_score, {
        "combined_score": combined_score,
        "accuracy": accuracy,
        "coverage_weight": coverage_weight,
        "resolved": matches,
        "total": len(commands),
        "status": "ok" if compiled else "compile_failed",
    }


def _command_from_tool_call(tool_call: dict) -> str:
    function = tool_call["function"]
    arguments = json.loads(function["arguments"])
    return arguments["command"]


def _trajectory_self_tests(trajectory: Path, max_self_tests: int) -> list[dict]:
    messages = json.loads(trajectory.read_text())["messages"]
    commands: dict[str, str] = {}
    tests: list[dict] = []
    seen: set[str] = set()
    for message in messages:
        if message.get("role") == "assistant":
            for action in message.get("extra", {}).get("actions", []):
                commands[action["tool_call_id"]] = action["command"]
            for tool_call in message.get("tool_calls", []) or []:
                commands[tool_call["id"]] = _command_from_tool_call(tool_call)
        if message.get("role") == "tool":
            command = commands.get(message["tool_call_id"])
            if not command or not _runs_executable(command):
                continue
            if command in seen:
                continue
            seen.add(command)
            tests.append(
                {
                    "command": command,
                    "output": message.get("extra", {}).get("output", _tool_output(message["content"])),
                    "returncode": message.get("extra", {})["returncode"],
                    "exception_info": message.get("extra", {}).get("exception_info", ""),
                }
            )
    return tests[:max_self_tests]


def _runs_executable(command: str) -> bool:
    return bool(re.search(r"(^|[;&|(\n]\s*)(\./executable|/workspace/executable)(\s|$)", command))


def _tool_output(content: str) -> str:
    start = content.find("<output>")
    end = content.rfind("</output>")
    if start == -1 or end == -1:
        return ""
    output = content[start + len("<output>") : end]
    return output[1:] if output.startswith("\n") else output


def _trajectory_score(
    config: EvolutionConfig, inst: dict, project_dir: Path, trajectory: Path
) -> tuple[float, dict[str, float | int | str]]:
    expected = _trajectory_self_tests(trajectory, config.max_self_tests)
    metadata_dir = project_dir / ".programbench"
    metadata_dir.mkdir(exist_ok=True)
    artifact_dir = project_dir.parent if project_dir.name == "project" else metadata_dir
    (metadata_dir / "trajectory_self_tests.json").write_text(json.dumps(expected, indent=2))
    (artifact_dir / "trajectory_self_tests.json").write_text(json.dumps(expected, indent=2))
    if not expected:
        metrics: dict[str, float | int | str] = {
            "combined_score": 0.0,
            "accuracy": 0.0,
            "total": 0,
            "status": "no_trajectory_self_tests",
        }
        (metadata_dir / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2))
        (artifact_dir / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2))
        return 0.0, metrics

    return _score_expected_self_tests(config, inst, project_dir, expected, artifact_dir)


def _score_expected_self_tests(
    config: EvolutionConfig,
    inst: dict,
    project_dir: Path,
    expected: list[dict],
    artifact_dir: Path | None = None,
) -> tuple[float, dict[str, float | int | str]]:
    metadata_dir = project_dir / ".programbench"
    metadata_dir.mkdir(exist_ok=True)
    artifact_dir = artifact_dir or (project_dir.parent if project_dir.name == "project" else metadata_dir)
    commands = [test["command"] for test in expected]
    try:
        compiled, compile_output, actual = _run_candidate_commands(inst, config, project_dir, commands)
    except Exception as error:
        metrics: dict[str, float | int | str] = {
            "combined_score": 0.0,
            "accuracy": 0.0,
            "coverage_weight": _coverage_weight(config, len(expected)),
            "resolved": 0,
            "total": len(expected),
            "status": "score_failed",
            "error_type": type(error).__name__,
            "error": _truncate(str(error), 2000),
        }
        candidate_self_tests = json.dumps(
            {
                "compiled": False,
                "compile_output": "",
                "expected": expected,
                "actual": [],
                "matches": 0,
                "total": len(expected),
                "accuracy": 0.0,
                "coverage_weight": metrics["coverage_weight"],
                "combined_score": 0.0,
                "scoring_error": metrics["error"],
                "scoring_error_type": metrics["error_type"],
            },
            indent=2,
        )
        (metadata_dir / "candidate_self_tests.json").write_text(candidate_self_tests)
        (artifact_dir / "candidate_self_tests.json").write_text(candidate_self_tests)
        (metadata_dir / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2))
        (artifact_dir / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2))
        return 0.0, metrics

    matches = sum(
        e["returncode"] == a["returncode"]
        and e["output"] == a["output"]
        and e["exception_info"] == a["exception_info"]
        for e, a in zip(expected, actual)
    )
    accuracy = matches / len(expected) if compiled else 0.0
    coverage_weight = _coverage_weight(config, len(expected))
    combined_score = accuracy * coverage_weight
    candidate_self_tests = json.dumps(
        {
            "compiled": compiled,
            "compile_output": compile_output,
            "expected": expected,
            "actual": actual,
            "matches": matches,
            "total": len(expected),
            "accuracy": accuracy,
            "coverage_weight": coverage_weight,
            "combined_score": combined_score,
        },
        indent=2,
    )
    (metadata_dir / "candidate_self_tests.json").write_text(candidate_self_tests)
    (artifact_dir / "candidate_self_tests.json").write_text(candidate_self_tests)
    metrics: dict[str, float | int | str] = {
        "combined_score": combined_score,
        "accuracy": accuracy,
        "coverage_weight": coverage_weight,
        "resolved": matches,
        "total": len(expected),
        "status": "ok" if compiled else "compile_failed",
    }
    (metadata_dir / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2))
    (artifact_dir / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2))
    return combined_score, metrics


def _merge_io_pool(pool: list[dict], tests: list[dict]) -> list[dict]:
    seen = {test["command"] for test in pool}
    merged = list(pool)
    for test in tests:
        if test["command"] not in seen:
            seen.add(test["command"])
            merged.append(test)
    return merged


def _write_io_pool(run_dir: Path, pool: list[dict]) -> None:
    (run_dir / "io_sample_pool.json").write_text(json.dumps(pool, indent=2))


def _candidate_trajectory_self_tests(candidate: Candidate) -> list[dict]:
    path = candidate.project_dir / ".programbench" / "trajectory_self_tests.json"
    if path.exists():
        return json.loads(path.read_text())
    return _trajectory_self_tests(candidate.trajectory, 10**9) if candidate.trajectory else []


def _rescore_candidates_with_io_pool(
    config: EvolutionConfig, inst: dict, candidates: list[Candidate], io_pool: list[dict]
) -> None:
    for candidate in candidates:
        score, metrics = _score_expected_self_tests(config, inst, candidate.project_dir, io_pool)
        candidate.metrics = {
            **candidate.metrics,
            **metrics,
            "combined_score": score,
            "io_pool_total": len(io_pool),
            "score_source": "io_sample_pool",
        }
        metrics_json = json.dumps(candidate.metrics, indent=2)
        (candidate.project_dir / ".programbench" / "candidate_metrics.json").write_text(metrics_json)
        (candidate.project_dir.parent / "candidate_metrics.json").write_text(metrics_json)


def _score(
    config: EvolutionConfig, inst: dict, project_dir: Path, submission: Path
) -> tuple[float, dict[str, float | int | str]]:
    if not config.evaluate:
        return _self_score(config, inst, project_dir)

    branches = get_active_branches(inst)
    result = Evaluator(
        image_name=inst["image_name"],
        solution_branch="submission",
        submission_archive=submission,
        blob_dir=get_blob_dir(config.instance_id),
        tests_branches=branches,
        tests_by_branch={b: inst["branches"][b]["tests"] for b in branches if b in inst["branches"]},
        ignored_tests=get_ignored_tests(inst),
        ignored_branches=get_ignored_branches(inst),
        remove_hashes=inst.get("eval_clean_hashes", []),
        image_tag=config.image_tag,
        instance_id=config.instance_id,
        docker_cpus=config.docker_cpus,
        branch_retries=config.branch_retries,
    ).run()
    score = result.without_ignored(get_ignored_tests(inst)).score
    submission.with_suffix(".eval.json").write_text(result.model_dump_json(indent=2))
    return score, {
        "combined_score": score,
        "accuracy": score,
        "resolved": result.n_resolved,
        "total": len(result),
        "system_errors": result.n_system_errors,
        "status": result.error_code or "ok",
    }


def _copy_base_candidate(config: EvolutionConfig, candidate_dir: Path, submission: Path, trajectory: Path) -> None:
    shutil.copy2(submission, candidate_dir / "submission.tar.gz")
    shutil.copy2(trajectory, candidate_dir / f"{config.instance_id}.traj.json")
    _extract_submission(candidate_dir / "submission.tar.gz", candidate_dir / "project")


def _base_command(
    config: EvolutionConfig, output_dir: Path, step_limit: int | None = None, extra_configs: list[Path] | None = None
) -> list[str]:
    model = config.base_model
    model_class = config.base_model_class
    provider = resolve_provider(model, model_class, config.alternative_base_url, config.alternative_api_key_env)
    if provider:
        model = provider.mini_model
        model_class = provider.mini_model_class
    command = [
        *shlex.split(config.base_command),
        "--filter",
        f"^{config.instance_id}$",
        "--output",
        str(output_dir),
        "--model",
        model,
        "--workers",
        str(config.base_workers),
        "--redo-existing",
    ]
    if model_class != "auto":
        command.extend(["--model-class", model_class])
    for path in config.base_configs:
        command.extend(["-c", str(path)])
    for path in extra_configs or []:
        command.extend(["-c", str(path)])
    if step_limit:
        command.extend(["-c", f"agent.step_limit={step_limit}"])
    return command


def _base_env(config: EvolutionConfig) -> dict[str, str]:
    return {
        **os.environ,
        **provider_env(resolve_provider(
            config.base_model,
            config.base_model_class,
            config.alternative_base_url,
            config.alternative_api_key_env,
        )),
    }


def _base_run_args(config: EvolutionConfig) -> list[str]:
    from minisweagent.config import builtin_config_dir, get_config_from_spec
    from minisweagent.utils.serialize import recursive_merge

    merged = recursive_merge(
        yaml.safe_load((builtin_config_dir / "benchmarks" / "programbench.yaml").read_text()),
        *(get_config_from_spec(path) for path in config.base_configs),
    )
    return list(merged["environment"]["run_args"])


def _truncate(value: str, limit: int = 2000) -> str:
    return value if len(value) <= limit else f"{value[:limit]}\n...[truncated {len(value) - limit} chars]"


def _visible_metrics(candidate: Candidate) -> dict[str, float | int | str]:
    return {
        key: value
        for key, value in candidate.metrics.items()
        if key not in {"selection_score", "interstage_seed"}
    }


def _parent_self_test_summary(parent: Candidate, limit: int = 24) -> str:
    path = parent.project_dir / ".programbench" / "candidate_self_tests.json"
    if not path.exists():
        path = parent.project_dir / ".programbench" / "self_tests.json"
    if not path.exists():
        return "No parent self-test replay data was recorded."

    data = json.loads(path.read_text())
    expected = data.get("expected", [])
    actual = data.get("actual", [])
    rows = []
    replay = []
    for index, (expected_test, actual_test) in enumerate(zip(expected, actual), start=1):
        matched = (
            expected_test["returncode"] == actual_test["returncode"]
            and expected_test["output"] == actual_test["output"]
            and expected_test["exception_info"] == actual_test["exception_info"]
        )
        replay.append((matched, index, expected_test, actual_test))
    for matched, index, expected_test, actual_test in sorted(replay, key=lambda item: item[0]):
        if len(rows) >= limit:
            break
        rows.append(
            f"## {'PASS' if matched else 'FAIL'} {index}: `{expected_test['command']}`\n\n"
            f"expected returncode: {expected_test['returncode']}\n"
            f"actual returncode: {actual_test['returncode']}\n\n"
            f"expected output:\n```\n{_truncate(expected_test['output'], 1000)}\n```\n\n"
            f"actual output:\n```\n{_truncate(actual_test['output'], 1000)}\n```\n"
        )
    return "\n".join(rows) if rows else "No comparable parent self-test cases were recorded."


def _default_guided_stage_plans(count: int) -> list[str]:
    return [
        "Preserve the parent implementation when one exists, then focus on fixing the highest-value failed "
        "self-test replay cases with targeted black-box experiments.",
        "Map the CLI surface systematically: options, positional arguments, stdin behavior, exit codes, and "
        "error formatting. Keep already-passing behavior stable while filling coverage gaps.",
        "Probe edge cases and format details that are easy to miss, especially empty input, invalid flags, "
        "boundary values, file handling, and stderr/stdout separation.",
    ][:count] + [
        f"Explore uncovered behavior cluster {index + 1} while preserving any parent behavior that already passes."
        for index in range(max(0, count - 3))
    ]


def _parse_guided_stage_plans(text: str, count: int) -> list[str]:
    start = text.find("[")
    end = text.rfind("]")
    data = json.loads(text[start : end + 1])
    plans = [
        item
        if isinstance(item, str)
        else "\n".join(f"{key}: {value}" for key, value in item.items())
        for item in data
    ]
    return (plans + _default_guided_stage_plans(count))[:count]


def _guided_stage_plans(config: EvolutionConfig, run_dir: Path, stage: int, parent: Candidate | None) -> list[str]:
    plans_path = run_dir / f"stage_{stage}_guided_plans.json"
    if plans_path.exists():
        return json.loads(plans_path.read_text())

    provider = resolve_provider(
        config.base_model,
        config.base_model_class,
        config.alternative_base_url,
        config.alternative_api_key_env,
    )
    if not provider or provider.api_key_env not in os.environ:
        plans = _default_guided_stage_plans(config.islands)
    else:
        parent_context = _parent_context(parent, config.base_strategy) if parent else "No parent candidate exists yet."
        try:
            plans = _parse_guided_stage_plans(
                chat_completion(
                    provider,
                    [
                        {
                            "role": "system",
                            "content": "You design concise, complementary SWE-agent plans for black-box CLI reimplementation.",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"ProgramBench instance: {config.instance_id}\n"
                                f"Stage: {stage}\n"
                                f"Number of island plans needed: {config.islands}\n\n"
                                "Each island will receive the same original ProgramBench task prompt and the same "
                                "parent/error feedback below. Propose complementary plans that keep the parent as the "
                                "starting point when it exists, preserve already-passing behavior, and focus on different "
                                "failure modes or unexplored behavior areas. Do not ask islands to rewrite from scratch or "
                                "switch architecture merely to be different.\n\n"
                                f"{parent_context}\n\n"
                                "Return only a JSON array of plan strings."
                            ),
                        },
                    ],
                    temperature=0.7,
                    max_tokens=4000,
                ),
                config.islands,
            )
        except (TimeoutError, OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as error:
            (run_dir / f"stage_{stage}_guided_plans_error.txt").write_text(f"{type(error).__name__}: {error}")
            plans = _default_guided_stage_plans(config.islands)
    plans_path.write_text(json.dumps(plans, indent=2))
    (run_dir / f"stage_{stage}_guided_plans.md").write_text(
        "\n\n".join(f"## Island {index}\n\n{plan}" for index, plan in enumerate(plans))
    )
    return plans


def _guided_stage_context(
    stage: int,
    stage_iteration: int,
    island: int,
    parent: Candidate | None,
    plan: str,
) -> str:
    parent_text = (
        f"The common stage seed is parent candidate `{parent.id}`. You may copy it from "
        "`/programbench_parent`. Continue from that implementation when useful, preserve behavior that already "
        "passes, and use the assigned plan below to choose what to improve next."
        if parent
        else "This stage starts from the default empty ProgramBench workspace."
    )
    return (
        f"Stage: {stage}\n"
        f"Stage iteration: {stage_iteration}\n"
        f"Island: {island}\n\n"
        f"{parent_text}\n\n"
        "Assigned plan for this island:\n"
        f"{plan}\n\n"
        "Guidance for this run:\n"
        "- Treat the assigned plan as a priority, not as permission to discard working parent behavior.\n"
        "- Prefer behavioral experiments against `/workspace/executable` that clarify the plan's assumptions.\n"
        "- Fix concrete mismatches from parent feedback before making broad rewrites.\n"
        "- Before submitting, write `DIO_GUIDED_SUMMARY.md` explaining the main behavior model, important "
        "design choices, tests you ran, and what this plan improved or left unresolved.\n"
    )


def _parent_context(parent: Candidate, base_strategy: str) -> str:
    if base_strategy == "alphaevolve":
        return (
            "# Parent Candidate Context\n\n"
            f"Parent id: `{parent.id}`\n\n"
            "The previous candidate project is mounted read-only at `/programbench_parent`.\n"
            "Use it as a starting point when it is helpful, for example:\n\n"
            "```bash\n"
            "cp -a /programbench_parent/. .\n"
            "```\n\n"
            "## Parent Metrics\n\n"
            f"```json\n{json.dumps(_visible_metrics(parent), indent=2)}\n```\n"
        )

    report = parent.project_dir / "AGENT_REPORT.md"
    return (
        "# Parent Candidate Context\n\n"
        f"Parent id: `{parent.id}`\n\n"
        "The previous candidate project is mounted read-only at `/programbench_parent`.\n"
        "Use it as a starting point when it is helpful, for example:\n\n"
        "```bash\n"
        "cp -a /programbench_parent/. .\n"
        "```\n\n"
        "Continue development from that project, fix the issues below, and keep using the original "
        "`./executable` in `/workspace` only for behavioral observation.\n\n"
        "## Parent Metrics\n\n"
        f"```json\n{json.dumps(_visible_metrics(parent), indent=2)}\n```\n\n"
        "## Parent Agent Report\n\n"
        f"{_truncate(report.read_text()) if report.exists() else 'No AGENT_REPORT.md was found.'}\n\n"
        "## Parent Self-Test Replay\n\n"
        f"{_parent_self_test_summary(parent)}\n"
    )


def _parent_base_config(config: EvolutionConfig, candidate_dir: Path, parent: Candidate | None) -> list[Path]:
    if not parent:
        return []

    candidate_dir.mkdir(parents=True, exist_ok=True)
    context = _parent_context(parent, config.base_strategy)
    (candidate_dir / "parent_context.md").write_text(context)
    (candidate_dir / "parent_feedback.md").write_text(context)
    config_path = candidate_dir / "parent-mini-swe.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "instance_template": (
                        _programbench_instance_template()
                        + "\n\n## Evolution Parent Context\n\n"
                        + "{% raw %}\n"
                        + context
                        + "\n{% endraw %}"
                    )
                },
                "environment": {
                    "run_args": [*_base_run_args(config), "-v", f"{parent.project_dir.resolve()}:/programbench_parent:ro"]
                },
            },
            sort_keys=False,
        )
    )
    return [config_path]


def _guided_base_config(config: EvolutionConfig, candidate_dir: Path, context: str) -> Path | None:
    if not context:
        return None

    candidate_dir.mkdir(parents=True, exist_ok=True)
    (candidate_dir / "guided_context.md").write_text(context)
    parent_context = candidate_dir / "parent_context.md"
    config_path = candidate_dir / "guided-mini-swe.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "instance_template": (
                        _programbench_instance_template()
                        + (
                            "\n\n## Evolution Parent Context\n\n"
                            + "{% raw %}\n"
                            + parent_context.read_text()
                            + "\n{% endraw %}"
                            if parent_context.exists()
                            else ""
                        )
                        + "\n\n## DIO-Agent Guided Diversity Context\n\n"
                        + "{% raw %}\n"
                        + context
                        + "\n{% endraw %}"
                    )
                }
            },
            sort_keys=False,
        )
    )
    return config_path


def _hypoq_base_config(config: EvolutionConfig, candidate_dir: Path, evidence: str) -> Path:
    candidate_dir.mkdir(parents=True, exist_ok=True)
    (candidate_dir / "hypoq_evidence.md").write_text(evidence)
    config_path = candidate_dir / "hypoq-mini-swe.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "instance_template": (
                        _programbench_instance_template()
                        + "\n\n## HypoQ Active Discovery Evidence\n\n"
                        + "{% raw %}\n"
                        + evidence
                        + "\n{% endraw %}"
                    )
                }
            },
            sort_keys=False,
        )
    )
    return config_path


def _programbench_instance_template() -> str:
    from minisweagent.config import builtin_config_dir

    return yaml.safe_load((builtin_config_dir / "benchmarks" / "programbench.yaml").read_text())["agent"][
        "instance_template"
    ]


def _parse_ints(spec: str) -> list[int]:
    return [int(part.strip()) for part in spec.split(",") if part.strip()]


def _base_stage_schedule(config: EvolutionConfig) -> list[tuple[int, int]]:
    if config.iterations == 0:
        return [(0, config.base_step_limit)]
    iterations = _parse_ints(config.base_stage_iterations)
    step_limits = _parse_ints(config.base_stage_step_limits)
    if len(iterations) != len(step_limits):
        raise ValueError("base_stage_iterations and base_stage_step_limits must have the same length")
    if sum(iterations) != config.iterations:
        raise ValueError("base_stage_iterations must sum to iterations")
    return list(zip(iterations, step_limits))


def _check_base_strategy(config: EvolutionConfig) -> None:
    if config.base_strategy not in {"staged", "dio-agent-guided", "alphaevolve"}:
        raise ValueError("base_strategy must be 'staged', 'dio-agent-guided', or 'alphaevolve'")


def _stage_config(config: EvolutionConfig, iterations: int, step_limit: int) -> EvolutionConfig:
    return EvolutionConfig(
        **{
            **asdict(config),
            "iterations": iterations,
            "base_step_limit": step_limit,
            "base_stage_iterations": str(iterations),
            "base_stage_step_limits": str(step_limit),
        }
    )


def _stage_seed(candidate: Candidate, island: int) -> Candidate:
    return replace(
        candidate,
        island=island,
        generation=0,
        metrics={
            **candidate.metrics,
            "selection_score": -1e9,
            "parent_combined_score": candidate.metrics.get("combined_score", candidate.score),
            "interstage_seed": 1,
        },
    )


def _run_base_candidate(
    config: EvolutionConfig,
    candidate_dir: Path,
    parent: Candidate | None,
    iteration: int,
    guided_context: str = "",
) -> tuple[Path, Path]:
    candidate_dir.mkdir(parents=True, exist_ok=True)
    extra_configs = [
        *_parent_base_config(config, candidate_dir, parent),
        *([path] if (path := _guided_base_config(config, candidate_dir, guided_context)) else []),
    ]
    mini_output = candidate_dir / "mini-swe"
    subprocess.run(
        _base_command(config, mini_output, config.base_step_limit, extra_configs),
        check=True,
        env={
            **_base_env(config),
            "MSWEA_COST_TRACKING": os.environ.get("MSWEA_COST_TRACKING", "ignore_errors"),
            "PROGRAMBENCH_PARENT_ID": parent.id if parent else "",
            "PROGRAMBENCH_ITERATION": str(iteration),
            "PROGRAMBENCH_STEP_LIMIT": str(config.base_step_limit),
        },
    )
    instance_dir = mini_output / config.instance_id
    if not (instance_dir / "submission.tar.gz").exists() or not (
        instance_dir / f"{config.instance_id}.traj.json"
    ).exists():
        raise RuntimeError(f"mini-swe-agent did not produce submission and trajectory in {instance_dir}")
    return instance_dir / "submission.tar.gz", instance_dir / f"{config.instance_id}.traj.json"


def _mutate(config: EvolutionConfig, inst: dict, parent: Candidate, child_dir: Path, iteration: int) -> None:
    _copy_project(parent.project_dir, child_dir)
    _write_observations(config, inst, child_dir)
    if config.mutation_command:
        subprocess.run(
            config.mutation_command,
            shell=True,
            check=True,
            cwd=child_dir,
            env={
                **os.environ,
                "PROGRAMBENCH_CANDIDATE_DIR": str(child_dir.resolve()),
                "PROGRAMBENCH_PARENT_DIR": str(parent.project_dir.resolve()),
                "PROGRAMBENCH_PARENT_ID": parent.id,
                "PROGRAMBENCH_ISLAND": str(parent.island),
                "PROGRAMBENCH_ITERATION": str(iteration),
            },
        )


def _pick_parent(candidates: list[Candidate], rng: random.Random) -> Candidate:
    if len(candidates) == 1 or rng.random() < 0.7:
        return max(candidates, key=lambda c: c.score)
    return rng.choice(candidates)


def _record_trace(path: Path, candidate: Candidate) -> None:
    record = asdict(candidate)
    record["project_dir"] = str(candidate.project_dir)
    record["submission"] = str(candidate.submission) if candidate.submission else None
    record["trajectory"] = str(candidate.trajectory) if candidate.trajectory else None
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def _record_checkpoint_trace(config: EvolutionConfig, run_dir: Path, trace_path: Path, candidate: Candidate) -> None:
    _record_trace(trace_path, candidate)
    _write_checkpoint(config, run_dir, len(_read_completed_trace(trace_path)))


def _write_trace(path: Path, candidates: list[Candidate]) -> None:
    path.write_text("")
    for candidate in candidates:
        _record_trace(path, candidate)


def _candidate_from_record(record: dict) -> Candidate:
    return Candidate(
        id=record["id"],
        island=record["island"],
        project_dir=Path(record["project_dir"]),
        submission=Path(record["submission"]) if record["submission"] else None,
        trajectory=Path(record["trajectory"]) if record["trajectory"] else None,
        parent_id=record["parent_id"],
        generation=record["generation"],
        metrics=record["metrics"],
    )


def _completed_candidate(candidate: Candidate) -> bool:
    return bool(
        candidate.metrics
        and candidate.project_dir.exists()
        and (candidate.submission is None or candidate.submission.exists())
        and (candidate.trajectory is None or candidate.trajectory.exists())
    )


def _read_completed_trace(path: Path) -> list[Candidate]:
    if not path.exists():
        return []
    return [
        candidate
        for candidate in (_candidate_from_record(json.loads(line)) for line in path.read_text().splitlines() if line)
        if _completed_candidate(candidate)
    ]


def _copy_resume_trace(source: Path, destination: Path) -> None:
    if source != destination and source.exists() and not destination.exists():
        destination.write_text(source.read_text())


def _write_checkpoint(config: EvolutionConfig, run_dir: Path, completed: int) -> None:
    data = asdict(config)
    data["output_dir"] = str(config.output_dir)
    data["resume_from"] = str(config.resume_from) if config.resume_from else None
    (run_dir / "checkpoint.json").write_text(
        json.dumps(
            {
                "config": data,
                "completed_candidates": completed,
            },
            indent=2,
            default=str,
        )
    )


def _trim_island(candidates: list[Candidate]) -> list[Candidate]:
    return sorted(candidates, key=lambda c: (c.score, c.generation), reverse=True)[:20]


def _cheap_seed_candidate(
    config: EvolutionConfig,
    inst: dict,
    candidates_dir: Path,
    submissions_dir: Path,
    island: int,
) -> Candidate:
    candidate_id = f"seed-{island}"
    project_dir = candidates_dir / candidate_id / "project"
    _seed_project(project_dir, inst)
    submission = _make_submission(project_dir, submissions_dir / f"{candidate_id}.tar.gz")
    score, metrics = _score(config, inst, project_dir, submission)
    return Candidate(
        candidate_id,
        island,
        project_dir,
        submission=submission,
        metrics={**metrics, "combined_score": score},
    )


def _cheap_child_candidate(
    config: EvolutionConfig,
    inst: dict,
    candidates_dir: Path,
    submissions_dir: Path,
    parent: Candidate,
    iteration: int,
) -> Candidate:
    candidate_id = uuid.uuid4().hex[:12]
    project_dir = candidates_dir / candidate_id / "project"
    _mutate(config, inst, parent, project_dir, iteration)
    submission = _make_submission(project_dir, submissions_dir / f"{candidate_id}.tar.gz")
    score, metrics = _score(config, inst, project_dir, submission)
    return Candidate(
        id=candidate_id,
        island=parent.island,
        project_dir=project_dir,
        submission=submission,
        parent_id=parent.id,
        generation=parent.generation + 1,
        metrics={**metrics, "combined_score": score},
    )


def _base_candidate(
    config: EvolutionConfig,
    inst: dict,
    candidates_dir: Path,
    submissions_dir: Path,
    island: int,
    parent: Candidate | None,
    iteration: int,
    guided_context: str = "",
) -> Candidate:
    candidate_id = f"seed-{island}" if parent is None and iteration < 0 else f"seed-{iteration}-{island}"
    if parent:
        candidate_id = uuid.uuid4().hex[:12]
    candidate_dir = candidates_dir / candidate_id
    if guided_context:
        candidate_dir.mkdir(parents=True, exist_ok=True)
        (candidate_dir / "guided_context.md").write_text(guided_context)
    if guided_context:
        submission, trajectory = _run_base_candidate(config, candidate_dir, parent, iteration, guided_context)
    else:
        submission, trajectory = _run_base_candidate(config, candidate_dir, parent, iteration)
    _copy_base_candidate(config, candidate_dir, submission, trajectory)
    project_dir = candidate_dir / "project"
    submission = _make_submission(project_dir, submissions_dir / f"{candidate_id}.tar.gz")
    shutil.copy2(submission, candidate_dir / "submission.tar.gz")
    score, metrics = _trajectory_score(config, inst, project_dir, candidate_dir / f"{config.instance_id}.traj.json")
    return Candidate(
        id=candidate_id,
        island=island,
        project_dir=project_dir,
        submission=Path(submission),
        trajectory=candidate_dir / f"{config.instance_id}.traj.json",
        parent_id=parent.id if parent else None,
        generation=0 if parent is None else parent.generation + 1,
        metrics={**metrics, "base_step_limit": config.base_step_limit, "combined_score": score},
    )


def _hypoq_config(config: EvolutionConfig) -> HypoQConfig:
    return HypoQConfig(
        instance_id=config.instance_id,
        model=config.base_model,
        model_class=config.base_model_class,
        alternative_base_url=config.alternative_base_url,
        alternative_api_key_env=config.alternative_api_key_env,
        query_budget=config.hypoq_query_budget,
        hypothesis_count=config.hypoq_hypothesis_count,
        candidate_command_count=config.hypoq_candidate_command_count,
        queries_per_round=config.hypoq_queries_per_round,
        visible_priors=config.hypoq_visible_priors,
        timeout=config.hypoq_timeout,
        temperature=config.hypoq_temperature,
        max_output_chars=config.hypoq_max_output_chars,
    )


def _run_hypoq_base_candidate(
    config: EvolutionConfig, candidate_dir: Path, summary: HypoQSummary
) -> tuple[Path, Path]:
    candidate_dir.mkdir(parents=True, exist_ok=True)
    extra_configs = [_hypoq_base_config(config, candidate_dir, (candidate_dir / "hypoq_evidence.md").read_text())]
    mini_output = candidate_dir / "mini-swe"
    subprocess.run(
        _base_command(config, mini_output, config.base_step_limit, extra_configs),
        check=True,
        env={
            **_base_env(config),
            "MSWEA_COST_TRACKING": os.environ.get("MSWEA_COST_TRACKING", "ignore_errors"),
            "PROGRAMBENCH_HYPOQ_EVIDENCE_TOTAL": str(len(summary.evidence)),
            "PROGRAMBENCH_STEP_LIMIT": str(config.base_step_limit),
        },
    )
    instance_dir = mini_output / config.instance_id
    if not (instance_dir / "submission.tar.gz").exists() or not (
        instance_dir / f"{config.instance_id}.traj.json"
    ).exists():
        raise RuntimeError(f"mini-swe-agent did not produce submission and trajectory in {instance_dir}")
    return instance_dir / "submission.tar.gz", instance_dir / f"{config.instance_id}.traj.json"


def _copy_hypoq_artifacts(candidate_dir: Path, project_dir: Path, run_dir: Path) -> None:
    metadata_dir = project_dir / ".programbench"
    metadata_dir.mkdir(exist_ok=True)
    for name in ["hypoq_summary.json", "hypoq_evolution.json", "hypoq_evidence.md", "hypoq_evidence_self_tests.json"]:
        if (candidate_dir / name).exists():
            shutil.copy2(candidate_dir / name, metadata_dir / name)
            shutil.copy2(candidate_dir / name, run_dir / name)


def _dedupe_self_tests(tests: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for test in tests:
        if test["command"] in seen:
            continue
        seen.add(test["command"])
        result.append(test)
    return result


def _hypoq_candidate(
    config: EvolutionConfig,
    inst: dict,
    run_dir: Path,
    candidates_dir: Path,
    submissions_dir: Path,
) -> Candidate:
    candidate_id = "hypoq-0"
    candidate_dir = candidates_dir / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    hypoq_config = _hypoq_config(config)
    summary = run_hypoq_discovery(
        hypoq_config,
        inst,
        candidate_dir,
        lambda cleanroom_inst, commands: _run_cleanroom_commands(cleanroom_inst, config, commands),
    )
    submission, trajectory = _run_hypoq_base_candidate(config, candidate_dir, summary)
    _copy_base_candidate(config, candidate_dir, submission, trajectory)
    project_dir = candidate_dir / "project"
    _copy_hypoq_artifacts(candidate_dir, project_dir, run_dir)
    submission = _make_submission(project_dir, submissions_dir / f"{candidate_id}.tar.gz")
    shutil.copy2(submission, candidate_dir / "submission.tar.gz")

    trajectory_tests = _trajectory_self_tests(candidate_dir / f"{config.instance_id}.traj.json", config.max_self_tests)
    (project_dir / ".programbench" / "trajectory_self_tests.json").write_text(json.dumps(trajectory_tests, indent=2))
    (candidate_dir / "trajectory_self_tests.json").write_text(json.dumps(trajectory_tests, indent=2))
    expected = _dedupe_self_tests([record.to_self_test() for record in summary.evidence] + trajectory_tests)
    score, metrics = _score_expected_self_tests(config, inst, project_dir, expected, candidate_dir)
    metrics = {
        **metrics,
        "candidate_generator": "hypoq",
        "combined_score": score,
        "hypoq_query_budget": config.hypoq_query_budget,
        "hypoq_oracle_calls": summary.oracle_calls,
        "hypoq_llm_calls": summary.llm_calls,
        "hypoq_total_tokens": summary.total_tokens,
        "hypoq_evidence_total": len(summary.evidence),
        "trajectory_total": len(trajectory_tests),
        "score_source": "hypoq_plus_trajectory_pool",
    }
    metrics_json = json.dumps(metrics, indent=2)
    (project_dir / ".programbench" / "candidate_metrics.json").write_text(metrics_json)
    (candidate_dir / "candidate_metrics.json").write_text(metrics_json)
    return Candidate(
        id=candidate_id,
        island=0,
        project_dir=project_dir,
        submission=Path(submission),
        trajectory=candidate_dir / f"{config.instance_id}.traj.json",
        metrics=metrics,
    )


def run_evolution(config: EvolutionConfig) -> EvolutionResult:
    inst = _instance(config.instance_id)
    rng = random.Random(config.seed)
    run_dir = config.output_dir / config.instance_id
    resume_run_dir = (config.resume_from / config.instance_id) if config.resume_from else run_dir
    candidates_dir = run_dir / "candidates"
    submissions_dir = run_dir / "submissions"
    trace_path = run_dir / "evolution.jsonl"
    resume_trace_path = resume_run_dir / "evolution.jsonl"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    submissions_dir.mkdir(parents=True, exist_ok=True)
    if config.resume or config.resume_from:
        _copy_resume_trace(resume_trace_path, trace_path)
    completed = _read_completed_trace(trace_path) if config.resume or config.resume_from else []
    _write_checkpoint(config, run_dir, len(completed))
    if config.candidate_generator not in {"base", "cheap", "hypoq"}:
        raise ValueError("candidate_generator must be 'base', 'cheap', or 'hypoq'")
    _check_base_strategy(config)

    if config.candidate_generator == "hypoq":
        if completed:
            islands = [[completed[0]]]
        else:
            candidate = _hypoq_candidate(config, inst, run_dir, candidates_dir, submissions_dir)
            islands = [[candidate]]
            _record_checkpoint_trace(config, run_dir, trace_path, candidate)
    elif config.candidate_generator == "cheap":
        islands: list[list[Candidate]] = [[] for _ in range(config.islands)]
        for candidate in completed[: config.islands]:
            islands[candidate.island].append(candidate)
        for candidate in completed[config.islands :]:
            _pick_parent(islands[candidate.island], rng)
            islands[candidate.island].append(candidate)
            islands[candidate.island] = _trim_island(islands[candidate.island])

        for island in range(config.islands):
            if islands[island]:
                continue
            candidate = _cheap_seed_candidate(config, inst, candidates_dir, submissions_dir, island)
            islands[island].append(candidate)
            _record_checkpoint_trace(config, run_dir, trace_path, candidate)

        for iteration in range(len(completed[config.islands :]), config.iterations):
            island = iteration % config.islands
            candidate = _cheap_child_candidate(
                config, inst, candidates_dir, submissions_dir, _pick_parent(islands[island], rng), iteration
            )
            islands[island].append(candidate)
            islands[island] = _trim_island(islands[island])
            _record_checkpoint_trace(config, run_dir, trace_path, candidate)
    else:
        islands = [[] for _ in range(config.islands)]
        if config.base_strategy == "alphaevolve":
            if config.iterations == 0:
                if completed:
                    islands[0].append(completed[0])
                else:
                    candidate = _base_candidate(config, inst, candidates_dir, submissions_dir, 0, None, -1)
                    islands[0].append(candidate)
                    _record_checkpoint_trace(config, run_dir, trace_path, candidate)
            for candidate in completed:
                if config.iterations == 0:
                    continue
                if islands[candidate.island]:
                    _pick_parent(islands[candidate.island], rng)
                islands[candidate.island].append(candidate)
                islands[candidate.island] = _trim_island(islands[candidate.island])
            for iteration in range(len(completed[: config.iterations]), config.iterations):
                island = iteration % config.islands
                candidate = _base_candidate(
                    config,
                    inst,
                    candidates_dir,
                    submissions_dir,
                    island,
                    _pick_parent(islands[island], rng) if islands[island] else None,
                    iteration,
                )
                candidate.metrics = {**candidate.metrics, "base_strategy": "alphaevolve"}
                islands[island].append(candidate)
                islands[island] = _trim_island(islands[island])
                _record_checkpoint_trace(config, run_dir, trace_path, candidate)
        else:
            guided = config.base_strategy == "dio-agent-guided"
            previous_best: Candidate | None = None
            iteration_offset = 0
            io_pool: list[dict] = []
            trace_candidates = list(completed)
            all_stage_candidates = list(completed)
            if config.iterations == 0:
                if completed:
                    islands[0].append(completed[0])
                else:
                    candidate = _base_candidate(config, inst, candidates_dir, submissions_dir, 0, None, -1)
                    islands[0].append(candidate)
                    all_stage_candidates.append(candidate)
                    _record_checkpoint_trace(config, run_dir, trace_path, candidate)
            for stage, (stage_iterations, step_limit) in enumerate(_base_stage_schedule(config), start=1):
                if stage_iterations == 0:
                    continue
                stage_config = _stage_config(config, stage_iterations, step_limit)
                if previous_best:
                    islands = [[_stage_seed(previous_best, island)] for island in range(config.islands)]
                else:
                    islands = [[] for _ in range(config.islands)]

                stage_candidates: list[Candidate] = []
                guided_plans = _guided_stage_plans(config, run_dir, stage, previous_best) if guided else []
                for stage_iteration in range(stage_iterations):
                    iteration = iteration_offset + stage_iteration
                    island = stage_iteration % config.islands
                    if iteration < len(completed):
                        candidate = completed[iteration]
                        io_pool = _merge_io_pool(io_pool, _candidate_trajectory_self_tests(candidate))
                        stage_candidates.append(candidate)
                        if islands[candidate.island]:
                            _pick_parent(islands[candidate.island], rng)
                        islands[candidate.island].append(candidate)
                        islands[candidate.island] = _trim_island(islands[candidate.island])
                        continue
                    if guided and previous_best:
                        parent = _stage_seed(previous_best, island)
                    else:
                        parent = _pick_parent(islands[island], rng) if islands[island] else None
                    candidate = _base_candidate(
                        stage_config,
                        inst,
                        candidates_dir,
                        submissions_dir,
                        island,
                        parent,
                        iteration,
                        _guided_stage_context(stage, stage_iteration, island, parent, guided_plans[island])
                        if guided
                        else "",
                    )
                    candidate.metrics = {
                        **candidate.metrics,
                        "base_strategy": config.base_strategy,
                        "stage": stage,
                        "stage_iteration": stage_iteration,
                    }
                    io_pool = _merge_io_pool(io_pool, _candidate_trajectory_self_tests(candidate))
                    stage_candidates.append(candidate)
                    islands[island].append(candidate)
                    islands[island] = _trim_island(islands[island])
                    all_stage_candidates.append(candidate)
                    trace_candidates.append(candidate)
                    _record_checkpoint_trace(config, run_dir, trace_path, candidate)

                if io_pool:
                    _rescore_candidates_with_io_pool(stage_config, inst, stage_candidates, io_pool)
                    _write_io_pool(run_dir, io_pool)
                    _write_trace(trace_path, trace_candidates)
                previous_best = max(stage_candidates, key=lambda c: (c.score, c.generation))
                islands = [all_stage_candidates]
                iteration_offset += stage_iterations

    best = max((c for island in islands for c in island), key=lambda c: (c.score, c.generation))
    if best.submission:
        shutil.copy2(best.submission, run_dir / "submission.tar.gz")
    else:
        _make_submission(best.project_dir, run_dir / "submission.tar.gz")
    _write_checkpoint(config, run_dir, len(_read_completed_trace(trace_path)))
    return EvolutionResult(
        best_id=best.id,
        best_score=best.score,
        submission=run_dir / "submission.tar.gz",
    )
