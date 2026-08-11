from pathlib import Path

import typer

from programbench.constants import DOCKER_CPUS
from programbench.evolve.openrouter_mutator import app as openrouter_app
from programbench.evolve.runner import EvolutionConfig, run_evolution

app = typer.Typer(no_args_is_help=True)
app.add_typer(openrouter_app, name="openrouter")


@app.command()
def run(
    instance_id: str = typer.Argument(..., help="ProgramBench instance id"),
    output_dir: Path = typer.Option(Path("output/evolve"), "-o", "--output-dir", help="Output directory"),
    iterations: int = typer.Option(10, "-i", "--iterations", help="Evolution iterations"),
    islands: int = typer.Option(3, "--islands", help="Number of island populations"),
    candidate_generator: str = typer.Option(
        "base",
        "--candidate-generator",
        help="Candidate generator: base runs mini-swe-agent; cheap uses the OpenRouter mutator loop",
    ),
    base_strategy: str = typer.Option(
        "staged",
        "--base-strategy",
        "--evolve-strategy",
        help=(
            "Base generator strategy: staged for DIO-style curriculum, dio-agent-guided for serial guided "
            "islands, alphaevolve for single-stage island evolution"
        ),
    ),
    base_command: str = typer.Option(
        ".venv/bin/python -m minisweagent.run.utilities.mini_extra programbench",
        "--base-command",
        help="mini-swe-agent ProgramBench command for base-style candidates",
    ),
    base_model: str = typer.Option(
        "openrouter/deepseek/deepseek-v4-pro",
        "--base-model",
        help="Model passed to mini-swe-agent for base-style candidates",
    ),
    base_model_class: str = typer.Option(
        "auto", "--base-model-class", help="mini-swe-agent model class for base-style candidates"
    ),
    alternative_base_url: str = typer.Option(
        "http://34.219.48.56:8080/api/v1",
        "--alternative-base-url",
        help="OpenAI-compatible base URL for alternative/* models",
    ),
    alternative_api_key_env: str = typer.Option(
        "ALTERNATIVE_API_KEY",
        "--alternative-api-key-env",
        help="Environment variable containing the alternative API key",
    ),
    base_config: list[Path] = typer.Option([], "--base-config", help="Extra mini-swe-agent config file"),
    base_workers: int = typer.Option(1, "--base-workers", help="mini-swe-agent workers per candidate run"),
    base_step_limit: int = typer.Option(200, "--base-step-limit", help="Maximum mini-swe-agent steps"),
    base_stage_iterations: str = typer.Option(
        "3,3,4", "--base-stage-iterations", help="Base generator stage iteration counts"
    ),
    base_stage_step_limits: str = typer.Option(
        "100,200,300", "--base-stage-step-limits", help="Base generator stage step limits"
    ),
    mutation_command: str = typer.Option("", "--mutation-command", help="Command that mutates a candidate project"),
    probe_command: list[str] = typer.Option([], "--probe-command", help="Command to run against the task image"),
    self_test_command: list[str] = typer.Option(
        [], "--self-test-command", help="Command to compare between black-box and candidate executables"
    ),
    max_self_tests: int = typer.Option(20, "--max-self-tests", help="Maximum inference-time self tests per candidate"),
    coverage_target: int = typer.Option(20, "--coverage-target", help="Self-test count that receives full coverage weight"),
    evaluate: bool = typer.Option(False, "--evaluate", help="Run ProgramBench evaluation for each candidate"),
    image_tag: str = typer.Option("task", "--image-tag", help="ProgramBench evaluation Docker image tag"),
    probe_image_tag: str = typer.Option("task_cleanroom", "--probe-image-tag", help="Docker image tag used for probes"),
    docker_cpus: int = typer.Option(DOCKER_CPUS, "--docker-cpus", help="Docker CPUs per container"),
    branch_retries: int = typer.Option(0, "--branch-retries", help="ProgramBench branch retries"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    resume: bool = typer.Option(False, "--resume", help="Resume from completed candidates in output-dir"),
    resume_from: Path | None = typer.Option(None, "--resume-from", help="Read checkpoint from another output-dir"),
    hypoq_query_budget: int = typer.Option(6, "--hypoq-query-budget", help="HypoQ active query budget"),
    hypoq_hypothesis_count: int = typer.Option(3, "--hypoq-hypothesis-count", help="HypoQ hypothesis count"),
    hypoq_candidate_command_count: int = typer.Option(
        8, "--hypoq-candidate-command-count", help="HypoQ candidate command count per round"
    ),
    hypoq_queries_per_round: int = typer.Option(2, "--hypoq-queries-per-round", help="HypoQ queries per round"),
    hypoq_visible_priors: int = typer.Option(4, "--hypoq-visible-priors", help="HypoQ fixed prior command count"),
    hypoq_timeout: int = typer.Option(300, "--hypoq-timeout", help="HypoQ discovery timeout"),
    hypoq_temperature: float = typer.Option(0.7, "--hypoq-temperature", help="HypoQ LLM temperature"),
    hypoq_max_output_chars: int = typer.Option(
        4000, "--hypoq-max-output-chars", help="Maximum output chars per HypoQ evidence record"
    ),
) -> None:
    """Run ProgramBench-native island evolution over project submissions."""
    result = run_evolution(
        EvolutionConfig(
            instance_id=instance_id,
            output_dir=output_dir,
            iterations=iterations,
            islands=islands,
            candidate_generator=candidate_generator,
            base_strategy=base_strategy,
            base_command=base_command,
            base_model=base_model,
            base_model_class=base_model_class,
            alternative_base_url=alternative_base_url,
            alternative_api_key_env=alternative_api_key_env,
            base_configs=base_config,
            base_workers=base_workers,
            base_step_limit=base_step_limit,
            base_stage_iterations=base_stage_iterations,
            base_stage_step_limits=base_stage_step_limits,
            mutation_command=mutation_command,
            probe_commands=probe_command,
            self_test_commands=self_test_command,
            max_self_tests=max_self_tests,
            coverage_target=coverage_target,
            evaluate=evaluate,
            image_tag=image_tag,
            probe_image_tag=probe_image_tag,
            docker_cpus=docker_cpus,
            branch_retries=branch_retries,
            seed=seed,
            resume=resume,
            resume_from=resume_from,
            hypoq_query_budget=hypoq_query_budget,
            hypoq_hypothesis_count=hypoq_hypothesis_count,
            hypoq_candidate_command_count=hypoq_candidate_command_count,
            hypoq_queries_per_round=hypoq_queries_per_round,
            hypoq_visible_priors=hypoq_visible_priors,
            hypoq_timeout=hypoq_timeout,
            hypoq_temperature=hypoq_temperature,
            hypoq_max_output_chars=hypoq_max_output_chars,
        )
    )
    typer.echo(f"Best candidate: {result.best_id}")
    typer.echo(f"Score: {result.best_score:.3f}")
    typer.echo(f"Submission: {result.submission}")
