from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from programbench.evolve.llm_providers import chat_completion_with_usage, resolve_provider


@dataclass
class HypoQConfig:
    instance_id: str
    model: str
    model_class: str = "auto"
    alternative_base_url: str = "http://34.219.48.56:8080/api/v1"
    alternative_api_key_env: str = "ALTERNATIVE_API_KEY"
    query_budget: int = 6
    hypothesis_count: int = 3
    candidate_command_count: int = 8
    queries_per_round: int = 2
    visible_priors: int = 4
    timeout: int = 300
    temperature: float = 0.7
    max_output_chars: int = 4000


@dataclass
class EvidenceRecord:
    id: str
    command: str
    output: str
    returncode: int
    exception_info: str = ""
    source: str = "hypoq"

    def to_self_test(self) -> dict:
        return {
            "command": self.command,
            "output": self.output,
            "returncode": self.returncode,
            "exception_info": self.exception_info,
            "source": self.source,
        }


@dataclass
class BehaviorHypothesis:
    name: str
    natural_language_rule: str
    status: str = "alive"
    evidence: str = ""


@dataclass
class HypoQSummary:
    evidence: list[EvidenceRecord] = field(default_factory=list)
    hypotheses: list[BehaviorHypothesis] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    oracle_calls: int = 0
    stop_reason: str = "ok"

    @property
    def total_tokens(self) -> int:
        return sum(int(event.get("total_tokens", 0)) for event in self.events)


def run_hypoq_discovery(config: HypoQConfig, inst: dict, output_dir: Path, runner) -> HypoQSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = HypoQSummary()
    prior_commands = _prior_commands(config.visible_priors)
    summary.evidence.extend(_evidence_from_results(runner(inst, prior_commands), config.max_output_chars))
    summary.oracle_calls += len(prior_commands)

    provider = resolve_provider(
        config.model,
        config.model_class,
        config.alternative_base_url,
        config.alternative_api_key_env,
    )
    if not provider or config.query_budget <= 0:
        summary.stop_reason = "no_llm_discovery" if not provider else "query_budget_exhausted"
        write_hypoq_artifacts(config, inst, output_dir, summary)
        return summary

    summary.hypotheses = _hypothesize(config, provider, inst, summary)
    seen = {record.command for record in summary.evidence}
    queries_used = 0
    while queries_used < config.query_budget:
        commands = _candidate_commands(config, provider, inst, summary, seen)
        if not commands:
            summary.stop_reason = "no_candidate_commands"
            break
        chosen = commands[: min(config.queries_per_round, config.query_budget - queries_used)]
        summary.events.append({"event": "chosen_commands", "commands": chosen})
        records = _evidence_from_results(runner(inst, chosen), config.max_output_chars)
        summary.evidence.extend(records)
        seen.update(record.command for record in records)
        summary.oracle_calls += len(chosen)
        queries_used += len(chosen)
        summary.hypotheses = _refine(config, provider, inst, summary)

    if queries_used >= config.query_budget:
        summary.stop_reason = "query_budget_exhausted"
    write_hypoq_artifacts(config, inst, output_dir, summary)
    return summary


def write_hypoq_artifacts(config: HypoQConfig, inst: dict, output_dir: Path, summary: HypoQSummary) -> None:
    summary_json = {
        **asdict(summary),
        "total_tokens": summary.total_tokens,
        "config": asdict(config),
        "instance": {
            "instance_id": inst["instance_id"],
            "repository": inst.get("repository", ""),
            "language": inst.get("language", ""),
        },
    }
    (output_dir / "hypoq_summary.json").write_text(json.dumps(summary_json, indent=2))
    (output_dir / "hypoq_evolution.json").write_text(json.dumps(summary.events, indent=2))
    (output_dir / "hypoq_evidence_self_tests.json").write_text(
        json.dumps([record.to_self_test() for record in summary.evidence], indent=2)
    )
    (output_dir / "hypoq_evidence.md").write_text(render_evidence_markdown(inst, summary))


def render_evidence_markdown(inst: dict, summary: HypoQSummary) -> str:
    rows = [
        "# HypoQ Active Discovery Evidence",
        "",
        f"Task: `{inst['instance_id']}`",
        f"Repository: `{inst.get('repository', '')}`",
        f"Language: `{inst.get('language', '')}`",
        "",
        "## Behavioral Hypotheses",
        "",
    ]
    if summary.hypotheses:
        rows.extend(
            f"- `{hypothesis.name}` ({hypothesis.status}): {hypothesis.natural_language_rule}"
            for hypothesis in summary.hypotheses
        )
    else:
        rows.append("- No LLM hypotheses were generated.")
    rows.extend(["", "## Observed Black-Box I/O", ""])
    for index, record in enumerate(summary.evidence, start=1):
        rows.extend(
            [
                f"### {index}. `{record.command}`",
                "",
                f"returncode: `{record.returncode}`",
                f"exception_info: `{record.exception_info}`",
                "",
                "```",
                record.output,
                "```",
                "",
            ]
        )
    return "\n".join(rows)


def parse_json_response(text: str) -> object:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = min((index for index in (text.find("["), text.find("{")) if index >= 0), default=0)
    end = max(text.rfind("]"), text.rfind("}"))
    return json.loads(text[start : end + 1] if end >= start else text)


def sanitize_commands(commands: list[object], seen: set[str] | None = None) -> list[str]:
    seen = seen or set()
    accepted = []
    forbidden = re.compile(r"(\b(curl|wget|nc|ssh|git|docker|sudo)\b|/source|hidden|tests?\.json|/tests\b)")
    for item in commands:
        command = item["command"] if isinstance(item, dict) and "command" in item else item
        if not isinstance(command, str):
            continue
        command = " ".join(command.strip().split())
        if not command or command in seen or len(command) > 240:
            continue
        if not re.search(r"(^|[;&|(\s])(\./executable|/workspace/executable)(\s|$)", command):
            continue
        if forbidden.search(command):
            continue
        seen.add(command)
        accepted.append(command)
    return accepted


def _prior_commands(limit: int) -> list[str]:
    return [
        "./executable --help || true",
        "./executable -h || true",
        "./executable --version || true",
        "./executable || true",
    ][:limit]


def _evidence_from_results(results: list[dict], max_output_chars: int) -> list[EvidenceRecord]:
    return [
        EvidenceRecord(
            id=f"hypoq-{index}",
            command=result["command"],
            output=_truncate_output(result.get("output", ""), max_output_chars),
            returncode=int(result.get("returncode", 0)),
            exception_info=result.get("exception_info", ""),
        )
        for index, result in enumerate(results)
    ]


def _truncate_output(output: str, limit: int) -> str:
    if len(output) <= limit:
        return output
    half = max(1, limit // 2)
    return f"{output[:half]}\n...[truncated {len(output) - limit} chars]...\n{output[-half:]}"


def _hypothesize(config: HypoQConfig, provider, inst: dict, summary: HypoQSummary) -> list[BehaviorHypothesis]:
    data = _chat_json(
        config,
        provider,
        summary,
        [
            {"role": "system", "content": "You infer concise behavioral hypotheses for black-box CLI tools."},
            {
                "role": "user",
                "content": (
                    f"Task {inst['instance_id']} from {inst.get('repository', '')}, language {inst.get('language', '')}.\n"
                    f"Observed evidence:\n{render_evidence_markdown(inst, summary)}\n\n"
                    f"Return JSON list of {config.hypothesis_count} objects with keys name and natural_language_rule."
                ),
            },
        ],
    )
    return [
        BehaviorHypothesis(item["name"], item["natural_language_rule"])
        for item in (data if isinstance(data, list) else [])
        if isinstance(item, dict) and "name" in item and "natural_language_rule" in item
    ][: config.hypothesis_count]


def _candidate_commands(config: HypoQConfig, provider, inst: dict, summary: HypoQSummary, seen: set[str]) -> list[str]:
    data = _chat_json(
        config,
        provider,
        summary,
        [
            {
                "role": "system",
                "content": (
                    "You propose deterministic shell commands for active black-box querying. "
                    "Only run ./executable. Do not read source, hidden tests, or use network."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task {inst['instance_id']}.\n"
                    f"Known evidence:\n{render_evidence_markdown(inst, summary)}\n\n"
                    f"Current hypotheses:\n{json.dumps([asdict(h) for h in summary.hypotheses], indent=2)}\n\n"
                    f"Return JSON list of {config.candidate_command_count} objects with command and reason. "
                    "Choose commands likely to distinguish hypotheses: flags, invalid inputs, stdin pipelines, "
                    "small file cases created inline with shell redirection, and edge cases."
                ),
            },
        ],
    )
    return sanitize_commands(data if isinstance(data, list) else [], seen)[: config.candidate_command_count]


def _refine(config: HypoQConfig, provider, inst: dict, summary: HypoQSummary) -> list[BehaviorHypothesis]:
    data = _chat_json(
        config,
        provider,
        summary,
        [
            {"role": "system", "content": "You refine black-box CLI hypotheses using new evidence."},
            {
                "role": "user",
                "content": (
                    f"Task {inst['instance_id']}.\n"
                    f"Evidence:\n{render_evidence_markdown(inst, summary)}\n\n"
                    f"Previous hypotheses:\n{json.dumps([asdict(h) for h in summary.hypotheses], indent=2)}\n\n"
                    "Return JSON list of hypothesis objects with name, natural_language_rule, status, and evidence."
                ),
            },
        ],
    )
    hypotheses = []
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict) and "name" in item and "natural_language_rule" in item:
            hypotheses.append(
                BehaviorHypothesis(
                    item["name"],
                    item["natural_language_rule"],
                    item.get("status", "alive"),
                    item.get("evidence", ""),
                )
            )
    return hypotheses[: config.hypothesis_count] or summary.hypotheses


def _chat_json(config: HypoQConfig, provider, summary: HypoQSummary, messages: list[dict[str, str]]) -> object:
    text, usage = chat_completion_with_usage(provider, messages, temperature=config.temperature, timeout=config.timeout)
    summary.llm_calls += 1
    summary.events.append(
        {
            "event": "llm_call",
            "text_chars": len(text),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        }
    )
    return parse_json_response(text)
