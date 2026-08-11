import json
from pathlib import Path
import tarfile

import yaml

from programbench.evolve.runner import (
    Candidate,
    EvolutionConfig,
    _base_command,
    _base_env,
    _guided_base_config,
    _hypoq_base_config,
    _parent_base_config,
    _stage_seed,
    _trajectory_self_tests,
    run_evolution,
)
from programbench.evolve.hypoq import EvidenceRecord, HypoQSummary, sanitize_commands


def test_evolution_writes_project_submission(tmp_path: Path) -> None:
    result = run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            iterations=2,
            islands=2,
            candidate_generator="cheap",
            max_self_tests=0,
        )
    )

    assert result.best_score == 0.0
    assert result.submission == tmp_path / "testorg__calculator.abc1234" / "submission.tar.gz"
    with tarfile.open(result.submission) as tar:
        assert {"compile.sh", "NOTES.md"} <= set(tar.getnames())
    assert (tmp_path / "testorg__calculator.abc1234" / "evolution.jsonl").read_text().count("\n") == 4


def test_evolution_mutation_command_runs_in_child_project(tmp_path: Path) -> None:
    result = run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            iterations=1,
            islands=1,
            candidate_generator="cheap",
            max_self_tests=0,
            mutation_command="printf changed > marker.txt",
        )
    )

    with tarfile.open(result.submission) as tar:
        assert "marker.txt" in tar.getnames()


def test_evolution_self_tests_score_candidate_from_cleanroom_outputs(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    def fake_cleanroom(inst, config, commands):
        return [
            {
                "command": command,
                "output": "ProgramBench candidate for testorg__calculator.abc1234\n",
                "returncode": 0,
                "exception_info": "",
            }
            for command in commands
        ]

    def fake_candidate(inst, config, project_dir, commands):
        return True, "", [
            {
                "command": command,
                "output": "ProgramBench candidate for testorg__calculator.abc1234\n",
                "returncode": 0,
                "exception_info": "",
            }
            for command in commands
        ]

    monkeypatch.setattr(runner, "_run_cleanroom_commands", fake_cleanroom)
    monkeypatch.setattr(runner, "_run_candidate_commands", fake_candidate)

    result = run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            iterations=0,
            islands=1,
            candidate_generator="cheap",
            self_test_commands=["./executable"],
            coverage_target=1,
        )
    )

    assert result.best_score == 1.0
    assert '"accuracy": 1.0' in (tmp_path / "testorg__calculator.abc1234" / "candidates" / "seed-0"
                                / "project" / ".programbench" / "self_tests.json").read_text()


def test_trajectory_self_tests_extract_executable_calls(tmp_path: Path) -> None:
    trajectory = tmp_path / "run.traj.json"
    trajectory.write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {"arguments": json.dumps({"command": "./executable --help"})},
                            },
                            {
                                "id": "call-meta",
                                "function": {"arguments": json.dumps({"command": "file ./executable"})},
                            },
                            {
                                "id": "call-2",
                                "function": {"arguments": json.dumps({"command": "cat README.md"})},
                            },
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call-1",
                        "content": "<returncode>0</returncode>\n<output>\nhelp\n</output>\n",
                        "extra": {"returncode": 0, "exception_info": ""},
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call-meta",
                        "content": "<returncode>0</returncode>\n<output>\nELF\n</output>\n",
                        "extra": {"returncode": 0, "exception_info": ""},
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call-2",
                        "content": "<returncode>0</returncode>\n<output>\nreadme\n</output>\n",
                        "extra": {"returncode": 0, "exception_info": ""},
                    },
                ]
            }
        )
    )

    assert _trajectory_self_tests(trajectory, 20) == [
        {"command": "./executable --help", "output": "help\n", "returncode": 0, "exception_info": ""}
    ]


def test_base_command_uses_openrouter_model_class_for_cost_tracking(tmp_path: Path) -> None:
    assert _base_command(
        EvolutionConfig(instance_id="testorg__calculator.abc1234", base_model="openrouter/deepseek/test"),
        tmp_path,
        100,
    ) == [
        ".venv/bin/python",
        "-m",
        "minisweagent.run.utilities.mini_extra",
        "programbench",
        "--filter",
        "^testorg__calculator.abc1234$",
        "--output",
        str(tmp_path),
        "--model",
        "deepseek/test",
        "--workers",
        "1",
        "--redo-existing",
        "--model-class",
        "openrouter",
        "-c",
        "agent.step_limit=100",
    ]


def test_base_command_uses_alternative_openai_compatible_model(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ALT_KEY", "test-key")
    config = EvolutionConfig(
        instance_id="testorg__calculator.abc1234",
        base_model="alternative/deepseek-v4-pro",
        alternative_base_url="http://example.test/api/v1",
        alternative_api_key_env="ALT_KEY",
    )

    assert _base_command(config, tmp_path, 100) == [
        ".venv/bin/python",
        "-m",
        "minisweagent.run.utilities.mini_extra",
        "programbench",
        "--filter",
        "^testorg__calculator.abc1234$",
        "--output",
        str(tmp_path),
        "--model",
        "openai/deepseek-v4-pro",
        "--workers",
        "1",
        "--redo-existing",
        "--model-class",
        "litellm",
        "-c",
        "agent.step_limit=100",
    ]
    assert _base_env(config)["OPENAI_API_BASE"] == "http://example.test/api/v1"
    assert _base_env(config)["OPENAI_API_KEY"] == "test-key"


def test_base_generator_registers_submission_trajectory_and_metrics(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    def fake_base_candidate(config, candidate_dir, parent, iteration):
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho help\n")
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "extra": {"actions": [{"tool_call_id": "call-1", "command": "./executable --help"}]},
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call-1",
                            "content": "<returncode>0</returncode>\n<output>\nhelp\n</output>\n",
                            "extra": {"returncode": 0, "exception_info": ""},
                        },
                    ]
                }
            )
        )
        return submission, trajectory

    def fake_candidate(inst, config, project_dir, commands):
        return True, "", [{"command": commands[0], "output": "help\n", "returncode": 0, "exception_info": ""}]

    monkeypatch.setattr(runner, "_run_base_candidate", fake_base_candidate)
    monkeypatch.setattr(runner, "_run_candidate_commands", fake_candidate)

    result = run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            iterations=0,
            islands=1,
            coverage_target=1,
        )
    )

    candidate_dir = tmp_path / "testorg__calculator.abc1234" / "candidates" / "seed-0"
    assert result.best_score == 1.0
    assert result.submission.exists()
    assert (candidate_dir / "submission.tar.gz").exists()
    assert (candidate_dir / "testorg__calculator.abc1234.traj.json").exists()
    assert '"combined_score": 1.0' in (candidate_dir / "candidate_metrics.json").read_text()


def test_base_generator_keeps_candidate_when_trajectory_scoring_fails(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    def fake_base_candidate(config, candidate_dir, parent, iteration):
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho help\n")
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "extra": {"actions": [{"tool_call_id": "call-1", "command": "./executable --help"}]},
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call-1",
                            "content": "<returncode>0</returncode>\n<output>\nhelp\n</output>\n",
                            "extra": {"returncode": 0, "exception_info": ""},
                        },
                    ]
                }
            )
        )
        return submission, trajectory

    def failing_candidate(inst, config, project_dir, commands):
        raise BlockingIOError(35, "Resource temporarily unavailable")

    monkeypatch.setattr(runner, "_run_base_candidate", fake_base_candidate)
    monkeypatch.setattr(runner, "_run_candidate_commands", failing_candidate)

    result = run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            iterations=0,
            islands=1,
        )
    )

    candidate_dir = tmp_path / "testorg__calculator.abc1234" / "candidates" / "seed-0"
    metrics = json.loads((candidate_dir / "candidate_metrics.json").read_text())
    self_tests = json.loads((candidate_dir / "candidate_self_tests.json").read_text())
    assert result.best_score == 0.0
    assert result.submission.exists()
    assert metrics["status"] == "score_failed"
    assert metrics["error_type"] == "BlockingIOError"
    assert self_tests["scoring_error_type"] == "BlockingIOError"
    assert json.loads((tmp_path / "testorg__calculator.abc1234" / "evolution.jsonl").read_text())["metrics"][
        "status"
    ] == "score_failed"


def test_base_generator_uses_stage_step_limits_and_interstage_best(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    seen: list[tuple[int, int, str | None]] = []

    def fake_base_candidate(config, candidate_dir, parent, iteration):
        command = _base_command(config, candidate_dir / "mini-swe", config.base_step_limit)
        seen.append((iteration, int(command[-1].split("=")[1]), parent.id if parent else None))
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho help\n")
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(json.dumps({"messages": []}))
        return submission, trajectory

    def fake_trajectory_score(config, inst, project_dir, trajectory):
        return config.base_step_limit, {"total": 0}

    monkeypatch.setattr(runner, "_run_base_candidate", fake_base_candidate)
    monkeypatch.setattr(runner, "_trajectory_score", fake_trajectory_score)

    run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
        )
    )

    assert [step_limit for _, step_limit, _ in seen] == [100, 100, 100, 200, 200, 200, 300, 300, 300, 300]
    assert all(parent_id for _, _, parent_id in seen[3:6])
    assert all(parent_id for _, _, parent_id in seen[6:])
    assert (tmp_path / "testorg__calculator.abc1234" / "evolution.jsonl").read_text().count("\n") == 10


def test_staged_base_generator_selects_best_on_cumulative_io_pool(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    seen: list[tuple[int, str | None]] = []
    generated: dict[int, str] = {}

    def fake_base_candidate(config, candidate_dir, parent, iteration):
        seen.append((iteration, parent.id if parent else None))
        generated[iteration] = candidate_dir.name
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho unused\n")
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        command = "./executable a" if iteration == 0 else "./executable b"
        output = "A\n" if iteration == 0 else "B\n"
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "extra": {"actions": [{"tool_call_id": f"call-{iteration}", "command": command}]},
                        },
                        {
                            "role": "tool",
                            "tool_call_id": f"call-{iteration}",
                            "content": f"<returncode>0</returncode>\n<output>\n{output}</output>\n",
                            "extra": {"returncode": 0, "exception_info": ""},
                        },
                    ]
                }
            )
        )
        return submission, trajectory

    def fake_candidate(inst, config, project_dir, commands):
        candidate_id = project_dir.parent.name
        return True, "", [
            {
                "command": command,
                "output": (
                    "A\n"
                    if command.endswith(" a")
                    else "B\n"
                    if candidate_id == generated[1]
                    else "wrong\n"
                ),
                "returncode": 0,
                "exception_info": "",
            }
            for command in commands
        ]

    monkeypatch.setattr(runner, "_run_base_candidate", fake_base_candidate)
    monkeypatch.setattr(runner, "_run_candidate_commands", fake_candidate)

    run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            iterations=3,
            islands=1,
            base_stage_iterations="2,1",
            base_stage_step_limits="100,200",
            coverage_target=1,
        )
    )

    run_dir = tmp_path / "testorg__calculator.abc1234"
    assert seen[2] == (2, generated[1])
    assert [test["command"] for test in json.loads((run_dir / "io_sample_pool.json").read_text())] == [
        "./executable a",
        "./executable b",
    ]
    assert json.loads((run_dir / "candidates" / generated[1] / "candidate_metrics.json").read_text())[
        "score_source"
    ] == "io_sample_pool"


def test_guided_base_generator_fans_out_stage_plans(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    contexts: list[str] = []
    parent_ids: list[str | None] = []
    generated: dict[int, str] = {}

    def fake_base_candidate(config, candidate_dir, parent, iteration, guided_context=""):
        contexts.append(guided_context)
        parent_ids.append(parent.id if parent else None)
        generated[iteration] = candidate_dir.name
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho help\n")
        (project / "DIO_GUIDED_SUMMARY.md").write_text(f"approach-{iteration}")
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(json.dumps({"messages": []}))
        return submission, trajectory

    def fake_trajectory_score(config, inst, project_dir, trajectory):
        return (1.0 if project_dir.parent.name == generated.get(1) else 0.5), {"total": 0, "accuracy": 0.5}

    def fake_chat_completion(*args, **kwargs):
        raise TimeoutError("plan timeout")

    monkeypatch.setattr(runner, "_run_base_candidate", fake_base_candidate)
    monkeypatch.setattr(runner, "_trajectory_score", fake_trajectory_score)
    monkeypatch.setattr(runner, "chat_completion", fake_chat_completion)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    result = run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            iterations=4,
            islands=3,
            base_strategy="dio-agent-guided",
            base_stage_iterations="3,1",
            base_stage_step_limits="100,200",
        )
    )

    run_dir = tmp_path / "testorg__calculator.abc1234"
    assert "Assigned plan for this island" in contexts[0]
    assert "Preserve the parent implementation" in contexts[0]
    assert "Map the CLI surface systematically" in contexts[1]
    assert "Probe edge cases and format details" in contexts[2]
    assert "approach-0" not in contexts[1]
    assert "approach-1" not in contexts[2]
    assert parent_ids[:3] == [None, None, None]
    assert parent_ids[3] == generated[1]
    assert "common stage seed is parent candidate" in contexts[3]
    assert "Preserve the parent implementation" in contexts[3]
    assert "DIO-Agent Guided Diversity Context" not in contexts[1]
    assert "Map the CLI surface systematically" in (run_dir / "candidates" / generated[1] / "guided_context.md").read_text()
    assert json.loads((run_dir / "stage_1_guided_plans.json").read_text()) == [
        (
            "Preserve the parent implementation when one exists, then focus on fixing the highest-value failed "
            "self-test replay cases with targeted black-box experiments."
        ),
        (
            "Map the CLI surface systematically: options, positional arguments, stdin behavior, exit codes, and "
            "error formatting. Keep already-passing behavior stable while filling coverage gaps."
        ),
        (
            "Probe edge cases and format details that are easy to miss, especially empty input, invalid flags, "
            "boundary values, file handling, and stderr/stdout separation."
        ),
    ]
    assert "plan timeout" in (run_dir / "stage_1_guided_plans_error.txt").read_text()
    assert result.best_id == generated[1]
    assert {
        json.loads(line)["metrics"]["base_strategy"] for line in (run_dir / "evolution.jsonl").read_text().splitlines()
    } == {"dio-agent-guided"}


def test_alphaevolve_base_generator_uses_single_stage_parent_context(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    seen: list[tuple[int, int, str | None]] = []

    def fake_base_candidate(config, candidate_dir, parent, iteration):
        command = _base_command(config, candidate_dir / "mini-swe", config.base_step_limit)
        seen.append((iteration, int(command[-1].split("=")[1]), parent.id if parent else None))
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho help\n")
        if parent:
            _parent_base_config(config, candidate_dir, parent)
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(json.dumps({"messages": []}))
        return submission, trajectory

    def fake_trajectory_score(config, inst, project_dir, trajectory):
        return 0.5 + len(seen) / 100, {"total": 0, "accuracy": 0.5}

    monkeypatch.setattr(runner, "_run_base_candidate", fake_base_candidate)
    monkeypatch.setattr(runner, "_trajectory_score", fake_trajectory_score)

    run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            base_strategy="alphaevolve",
            base_step_limit=200,
            iterations=10,
            islands=3,
        )
    )

    assert [step_limit for _, step_limit, _ in seen] == [200] * 10
    assert [parent_id for _, _, parent_id in seen[:3]] == [None, None, None]
    assert all(parent_id for _, _, parent_id in seen[3:])
    assert not any("stage" in json.loads(line)["metrics"] for line in (
        tmp_path / "testorg__calculator.abc1234" / "evolution.jsonl"
    ).read_text().splitlines())
    parent_contexts = list((tmp_path / "testorg__calculator.abc1234" / "candidates").glob("*/parent_context.md"))
    assert parent_contexts
    assert "Parent Self-Test Replay" not in parent_contexts[0].read_text()


def test_alphaevolve_resume_skips_completed_candidates(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    calls: list[tuple[int, str | None]] = []

    def fake_base_candidate(config, candidate_dir, parent, iteration):
        calls.append((iteration, parent.id if parent else None))
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho help\n")
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(json.dumps({"messages": []}))
        return submission, trajectory

    def fake_trajectory_score(config, inst, project_dir, trajectory):
        return len(calls), {"total": 0}

    monkeypatch.setattr(runner, "_run_base_candidate", fake_base_candidate)
    monkeypatch.setattr(runner, "_trajectory_score", fake_trajectory_score)

    run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            base_strategy="alphaevolve",
            iterations=3,
            islands=2,
        )
    )
    calls.clear()
    run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            base_strategy="alphaevolve",
            iterations=5,
            islands=2,
            resume=True,
        )
    )

    assert [iteration for iteration, _ in calls] == [3, 4]
    assert all(parent_id for _, parent_id in calls)
    assert (tmp_path / "testorg__calculator.abc1234" / "evolution.jsonl").read_text().count("\n") == 5
    assert json.loads((tmp_path / "testorg__calculator.abc1234" / "checkpoint.json").read_text())[
        "completed_candidates"
    ] == 5


def test_resume_from_copies_trace_and_writes_new_submission(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    source = tmp_path / "old"
    destination = tmp_path / "new"
    calls: list[int] = []

    def fake_base_candidate(config, candidate_dir, parent, iteration):
        calls.append(iteration)
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho help\n")
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(json.dumps({"messages": []}))
        return submission, trajectory

    def fake_trajectory_score(config, inst, project_dir, trajectory):
        return len(calls), {"total": 0}

    monkeypatch.setattr(runner, "_run_base_candidate", fake_base_candidate)
    monkeypatch.setattr(runner, "_trajectory_score", fake_trajectory_score)

    run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=source,
            base_strategy="alphaevolve",
            iterations=2,
            islands=2,
        )
    )
    calls.clear()
    result = run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=destination,
            resume_from=source,
            base_strategy="alphaevolve",
            iterations=3,
            islands=2,
        )
    )

    assert calls == [2]
    assert result.submission == destination / "testorg__calculator.abc1234" / "submission.tar.gz"
    assert result.submission.exists()
    assert (destination / "testorg__calculator.abc1234" / "evolution.jsonl").read_text().count("\n") == 3


def test_parent_context_config_mounts_project_and_hides_selection_score(tmp_path: Path) -> None:
    base_config = tmp_path / "docker.yaml"
    base_config.write_text(
        yaml.safe_dump(
            {
                "environment": {
                    "run_args": ["--rm", "--network", "none", "--platform", "linux/amd64", "--user", "agent"]
                }
            }
        )
    )
    project = tmp_path / "parent-project"
    (project / ".programbench").mkdir(parents=True)
    (project / "AGENT_REPORT.md").write_text("implement --json next")
    (project / ".programbench" / "candidate_self_tests.json").write_text(
        json.dumps(
            {
                "expected": [
                    {"command": "./executable --json", "returncode": 0, "output": '{"ok":true}\n', "exception_info": ""}
                ],
                "actual": [
                    {"command": "./executable --json", "returncode": 1, "output": "unknown flag\n", "exception_info": ""}
                ],
            }
        )
    )
    parent = _stage_seed(
        Candidate(
            "parent",
            0,
            project,
            metrics={"combined_score": 0.75, "accuracy": 0.8, "coverage_weight": 0.94},
        ),
        1,
    )

    configs = _parent_base_config(
        EvolutionConfig(instance_id="testorg__calculator.abc1234", base_configs=[base_config], docker_cpus=4),
        tmp_path / "child",
        parent,
    )

    generated = yaml.safe_load(configs[0].read_text())
    assert f"{project.resolve()}:/programbench_parent:ro" in generated["environment"]["run_args"]
    assert "--platform" in generated["environment"]["run_args"]
    assert "implement --json next" in generated["agent"]["instance_template"]
    assert "./executable --json" in generated["agent"]["instance_template"]
    assert "0.75" in generated["agent"]["instance_template"]
    assert "-1000000000" not in generated["agent"]["instance_template"]

    guided_config = _guided_base_config(
        EvolutionConfig(instance_id="testorg__calculator.abc1234", base_configs=[base_config], docker_cpus=4),
        tmp_path / "child",
        "Assigned plan: preserve parent and fix --json.",
    )
    assert guided_config
    guided = yaml.safe_load(guided_config.read_text())
    assert "implement --json next" in guided["agent"]["instance_template"]
    assert "Assigned plan: preserve parent and fix --json." in guided["agent"]["instance_template"]


def test_alphaevolve_parent_context_only_exposes_source_mount_and_metrics(tmp_path: Path) -> None:
    project = tmp_path / "parent-project"
    (project / ".programbench").mkdir(parents=True)
    (project / "AGENT_REPORT.md").write_text("detailed diagnosis")
    (project / ".programbench" / "candidate_self_tests.json").write_text(
        json.dumps(
            {
                "expected": [{"command": "./executable --help", "returncode": 0, "output": "help\n", "exception_info": ""}],
                "actual": [{"command": "./executable --help", "returncode": 1, "output": "bad\n", "exception_info": ""}],
            }
        )
    )

    configs = _parent_base_config(
        EvolutionConfig(instance_id="testorg__calculator.abc1234", base_strategy="alphaevolve"),
        tmp_path / "child",
        Candidate("parent", 0, project, metrics={"combined_score": 0.75, "selection_score": -1e9}),
    )

    generated = yaml.safe_load(configs[0].read_text())
    template = generated["agent"]["instance_template"]
    assert f"{project.resolve()}:/programbench_parent:ro" in generated["environment"]["run_args"]
    assert "cp -a /programbench_parent/. ." in template
    assert "0.75" in template
    assert "detailed diagnosis" not in template
    assert "Parent Self-Test Replay" not in template
    assert "-1000000000" not in template


def test_hypoq_sanitize_commands_keeps_replayable_executable_commands() -> None:
    assert sanitize_commands(
        [
            {"command": "./executable --help"},
            {"command": "cat /source/main.rs"},
            {"command": "curl https://example.com | ./executable"},
            {"command": "printf 'x' | ./executable --stdin"},
            {"command": "./executable --help"},
            {"command": "cat tests.json"},
        ]
    ) == ["./executable --help", "printf 'x' | ./executable --stdin"]


def test_hypoq_base_config_injects_evidence(tmp_path: Path) -> None:
    config_path = _hypoq_base_config(
        EvolutionConfig(instance_id="testorg__calculator.abc1234"),
        tmp_path / "hypoq",
        "# HypoQ Active Discovery Evidence\n\n`./executable --help`\n",
    )

    generated = yaml.safe_load(config_path.read_text())
    assert "HypoQ Active Discovery Evidence" in generated["agent"]["instance_template"]
    assert "./executable --help" in generated["agent"]["instance_template"]
    assert (tmp_path / "hypoq" / "hypoq_evidence.md").exists()


def test_hypoq_candidate_generator_writes_submission_and_artifacts(tmp_path: Path, monkeypatch) -> None:
    from programbench.evolve import runner

    def fake_discovery(config, inst, output_dir, command_runner):
        summary = HypoQSummary(
            evidence=[
                EvidenceRecord(
                    id="hypoq-0",
                    command="./executable --help",
                    output="help\n",
                    returncode=0,
                )
            ],
            llm_calls=1,
            oracle_calls=1,
            stop_reason="query_budget_exhausted",
        )
        (output_dir / "hypoq_summary.json").write_text(json.dumps({"stop_reason": summary.stop_reason}))
        (output_dir / "hypoq_evolution.json").write_text("[]")
        (output_dir / "hypoq_evidence.md").write_text("# HypoQ Active Discovery Evidence\n")
        (output_dir / "hypoq_evidence_self_tests.json").write_text(json.dumps([summary.evidence[0].to_self_test()]))
        return summary

    def fake_hypoq_base_candidate(config, candidate_dir, summary):
        _hypoq_base_config(config, candidate_dir, (candidate_dir / "hypoq_evidence.md").read_text())
        project = candidate_dir / "fake-project"
        project.mkdir(parents=True)
        (project / "compile.sh").write_text("#!/usr/bin/env bash\ncp app executable\nchmod +x executable\n")
        (project / "app").write_text("#!/usr/bin/env bash\necho help\n")
        submission = candidate_dir / "fake-submission.tar.gz"
        with tarfile.open(submission, "w:gz") as tar:
            for path in sorted(project.rglob("*")):
                tar.add(path, arcname=path.relative_to(project))
        trajectory = candidate_dir / "fake.traj.json"
        trajectory.write_text(
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "function": {"arguments": json.dumps({"command": "./executable --version"})},
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call-1",
                            "content": "",
                            "extra": {"returncode": 0, "output": "v1\n", "exception_info": ""},
                        },
                    ]
                }
            )
        )
        return submission, trajectory

    def fake_score(config, inst, project_dir, expected, artifact_dir=None):
        assert [test["command"] for test in expected] == ["./executable --help", "./executable --version"]
        return 1.0, {"combined_score": 1.0, "accuracy": 1.0, "resolved": 2, "total": 2, "status": "ok"}

    monkeypatch.setattr(runner, "run_hypoq_discovery", fake_discovery)
    monkeypatch.setattr(runner, "_run_hypoq_base_candidate", fake_hypoq_base_candidate)
    monkeypatch.setattr(runner, "_score_expected_self_tests", fake_score)

    result = run_evolution(
        EvolutionConfig(
            instance_id="testorg__calculator.abc1234",
            output_dir=tmp_path,
            candidate_generator="hypoq",
            hypoq_query_budget=1,
        )
    )

    run_dir = tmp_path / "testorg__calculator.abc1234"
    assert result.best_id == "hypoq-0"
    assert result.best_score == 1.0
    assert result.submission.exists()
    assert (run_dir / "hypoq_summary.json").exists()
    assert (run_dir / "candidates" / "hypoq-0" / "hypoq-mini-swe.yaml").exists()
    assert json.loads((run_dir / "evolution.jsonl").read_text())["metrics"]["candidate_generator"] == "hypoq"
