from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path

import typer

from programbench.evolve.llm_providers import chat_completion, resolve_provider


app = typer.Typer(no_args_is_help=True)


def _read(path: Path) -> str:
    return path.read_text() if path.exists() else ""


def _tree(root: Path) -> str:
    return "\n".join(str(p.relative_to(root)) for p in sorted(root.rglob("*")) if p.is_file())


def _extract_files(text: str) -> dict[str, str]:
    files: dict[str, str] = {}
    pattern = re.compile(r"```(?:file:)?([^\n`]+)\n(.*?)```", re.DOTALL)
    for match in pattern.finditer(text):
        name = match.group(1).strip()
        if name and not name.startswith("/"):
            files[name] = match.group(2)
    return files


@app.command()
def mutate(
    candidate_dir: Path = typer.Option(
        Path(os.environ.get("PROGRAMBENCH_CANDIDATE_DIR", ".")),
        "--candidate-dir",
        help="Candidate project directory",
    ),
    model: str = typer.Option(
        "openrouter/deepseek/deepseek-v3.2",
        "--model",
        help="Model, e.g. openrouter/... or alternative/...",
    ),
    api_key_env: str = typer.Option("", "--api-key-env", help="Override API key environment variable"),
    alternative_base_url: str = typer.Option(
        "http://34.219.48.56:8080/api/v1",
        "--alternative-base-url",
        help="OpenAI-compatible base URL for alternative/* models",
    ),
) -> None:
    """Mutate the current ProgramBench project candidate with an OpenAI-compatible provider."""
    observations = _read(candidate_dir / ".programbench" / "observations.json")
    prompt = f"""You are adapting a ProgramBench project submission.

The project must contain a compile.sh that creates ./executable.
Rewrite or add files to improve behavior based on the black-box observations.
You may also add .programbench/self_test_commands.txt with one shell command per line.
Those commands should query ./executable on inputs you choose; ProgramBench will run
the same commands on the black-box executable and on your candidate executable, then
use exact output/exit-code agreement as the inference-time evolution score.
Return only fenced file blocks in this exact form:

```compile.sh
...
```

```.programbench/self_test_commands.txt
./executable --help
printf 'sample input\\n' | ./executable
```

Current project tree:
{_tree(candidate_dir)}

Current compile.sh:
{_read(candidate_dir / "compile.sh")}

Black-box observations:
{observations or "No observations were collected."}
"""
    provider = resolve_provider(model, alternative_base_url=alternative_base_url)
    if not provider:
        provider = resolve_provider(f"openrouter/{model}", alternative_base_url=alternative_base_url)
    if api_key_env:
        provider = replace(provider, api_key_env=api_key_env)
    content = chat_completion(
        provider,
        messages=[
            {"role": "system", "content": "You are a concise expert SWE-agent. Output only file blocks."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        top_p=0.95,
        max_tokens=16384,
    )
    (candidate_dir / ".programbench").mkdir(parents=True, exist_ok=True)
    (candidate_dir / ".programbench" / "mutator_response.txt").write_text(content)
    for name, body in _extract_files(content).items():
        path = candidate_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
