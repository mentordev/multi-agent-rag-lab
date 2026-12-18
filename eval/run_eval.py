"""Evaluation harness (Phase 3): retrieval hit rate, correctness, latency.

Usable as a script (`python eval/run_eval.py <profile> [--sweep]`) or via
`labctl evaluate`. Platform-agnostic: pathlib only, no OS-specific paths.
Profiles that fail prerequisite checks (e.g. pgvector without a DSN) are
recorded as skipped and evaluation continues with the remaining profiles.
"""

import gc
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from lab.registry import build_rag, check_profile, ingest_profile, resolve_config

SWEEP_PRESETS = [(400, 50), (800, 120), (1200, 200)]

# USD per 1M tokens (input, output); estimates only, may drift.
PRICES_PER_1M = {
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
}


class ConfirmationRequired(RuntimeError):
    def __init__(self, estimate):
        super().__init__("Paid evaluation requires confirmation")
        self.estimate = estimate


def _provider(cfg, default):
    if isinstance(cfg, str):
        return cfg
    if isinstance(cfg, dict):
        return cfg.get("provider") or cfg.get("framework") or default
    return default


def load_questions(path) -> list[dict]:
    questions = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(json.loads(line))
    return questions


def estimate_cost(config: dict, questions: list[dict], n_settings: int = 1) -> dict:
    components = config.get("components", {}) or {}
    llm_cfg = components.get("llm", "openai")
    emb_cfg = components.get("embedder", "openai")
    llm_provider = _provider(llm_cfg, "freellmapi")
    emb_provider = _provider(emb_cfg, "freellmapi")
    llm_model = llm_cfg.get("model", "gpt-4o-mini" if llm_provider == "openai" else "auto") if isinstance(llm_cfg, dict) else ("gpt-4o-mini" if llm_provider == "openai" else "auto")
    emb_model = emb_cfg.get("model", "text-embedding-3-small" if emb_provider == "openai" else "auto") if isinstance(emb_cfg, dict) else ("text-embedding-3-small" if emb_provider == "openai" else "auto")

    paid = llm_provider == "openai" or emb_provider == "openai"
    question_tokens = sum(max(1, len(q.get("question", "")) // 4) for q in questions)
    input_tokens = (question_tokens + len(questions) * 500) * n_settings
    output_tokens = len(questions) * 200 * n_settings

    cost = None
    if not paid:
        cost = 0.0
    elif llm_model in PRICES_PER_1M and emb_model in PRICES_PER_1M:
        llm_in, llm_out = PRICES_PER_1M[llm_model]
        emb_in, _ = PRICES_PER_1M[emb_model]
        cost = (input_tokens * emb_in + input_tokens * llm_in + output_tokens * llm_out) / 1_000_000

    return {
        "paid": paid,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "embedder_provider": emb_provider,
        "embedder_model": emb_model,
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "estimated_cost_usd": cost,
    }


def _correctness(answer: str, question: dict):
    expected = question.get("expected_answer_contains")
    if expected is None:
        return None
    if isinstance(expected, str):
        expected = [expected]
    lowered = answer.lower()
    return all(str(e).lower() in lowered for e in expected)


def _temp_profile(project_root: Path, profile_name: str, chunking: dict, storage_root: Path, config: dict, tmp_dir: Path):
    raw_path = project_root / "profiles" / f"{profile_name}.yaml"
    raw = yaml.safe_load(raw_path.read_text(encoding="utf-8")) or {}
    docs_path = Path(config.get("documents", {}).get("path", "documents"))
    if not docs_path.is_absolute():
        docs_path = (project_root / docs_path).resolve()
    raw.setdefault("documents", {})["path"] = str(docs_path)
    raw["chunking"] = {
        "chunk_size": chunking["chunk_size"],
        "chunk_overlap": chunking["chunk_overlap"],
    }
    raw["storage"] = {"root": str(storage_root)}
    profiles_dir = tmp_dir / "profiles"
    profiles_dir.mkdir(parents=True)
    (profiles_dir / f"{profile_name}.yaml").write_text(
        yaml.safe_dump(raw, sort_keys=False, default_flow_style=False, width=1000),
        encoding="utf-8",
    )
    return tmp_dir, profiles_dir


def _evaluate_setting(profile_name, project_root, config, questions, chunking,
                      estimate, components_factory, tmp_dir=None):
    chunk_size = chunking.get("chunk_size", 800)
    chunk_overlap = chunking.get("chunk_overlap", 120)

    if tmp_dir is not None:
        profiles_dir = tmp_dir / "profiles"
        storage_root = tmp_dir / "storage"
        setting_config = resolve_config(project_root, profile_name, profiles_dir)
        rebuild = True
    else:
        profiles_dir = Path("profiles")
        storage_root = Path(config.get("storage", {}).get("root", "storage"))
        if not storage_root.is_absolute():
            storage_root = project_root / storage_root
        setting_config = config
        rebuild = False

    if components_factory is not None:
        components = components_factory(profile_name, setting_config, str(storage_root))
    else:
        components = build_rag(profile_name, project_root, profiles_dir)

    report = ingest_profile(
        profile_name, project_root, profiles_dir=profiles_dir,
        rebuild=rebuild, components=components,
    )

    orchestrator = components["orchestrator"]
    records = []
    for question in questions:
        text = question.get("question", "")
        expected = question.get("expected_source", "")
        expected_base = Path(expected).name if expected else ""
        start = time.perf_counter()
        try:
            result = orchestrator.ask(text)
            latency_ms = (time.perf_counter() - start) * 1000
            sources = [
                Path(s.get("metadata", {}).get("source", "")).name
                for s in result.get("sources", [])
            ]
            answer = result.get("answer", "")
            records.append({
                "question": text,
                "expected_source": expected,
                "hit": bool(expected_base) and expected_base in sources,
                "correct": _correctness(answer, question),
                "latency_ms": round(latency_ms, 2),
                "sources": sources,
                "answer": answer,
            })
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            records.append({
                "question": text,
                "expected_source": expected,
                "hit": False,
                "correct": False,
                "latency_ms": round(latency_ms, 2),
                "sources": [],
                "answer": "",
                "error": str(e),
            })

    _close_components(components)
    total = len(records) or 1
    judged = [r for r in records if r["correct"] is not None]
    metrics = {
        "questions": len(records),
        "hit_rate": sum(1 for r in records if r["hit"]) / total,
        "correctness_rate": (sum(1 for r in judged if r["correct"]) / len(judged)) if judged else None,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in records) / total, 2),
        "errors": sum(1 for r in records if "error" in r),
        "ingestion_failures": len(report.get("failed", [])),
    }
    return {
        "profile": profile_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cost_estimate": estimate,
        "metrics": metrics,
        "ingest": {
            "loaded": len(report.get("loaded", [])),
            "processed": len(report.get("processed", [])),
            "unchanged": len(report.get("unchanged", [])),
            "deleted": len(report.get("deleted", [])),
            "skipped": report.get("skipped", []),
            "failed": report.get("failed", []),
            "chunks": report.get("chunks", 0),
        },
        "questions": records,
    }


def _close_components(components):
    store = components.get("vector_store") if isinstance(components, dict) else None
    for target in (store, getattr(store, "client", None)):
        close = getattr(target, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
    gc.collect()


def run_evaluation(profiles, project_root=Path("."), sweep=False, max_questions=None,
                   questions_path="eval/questions.jsonl", assume_confirmed=False,
                   components_factory=None) -> dict:
    project_root = Path(project_root)
    questions = load_questions(project_root / questions_path)
    if max_questions:
        questions = questions[:max_questions]
    settings = SWEEP_PRESETS if sweep else [None]
    qpath = project_root / questions_path

    results = []
    skipped = []
    for profile_name in profiles:
        is_valid, config, missing = check_profile(profile_name, project_root)
        if not is_valid:
            skipped.append({"profile": profile_name, "reasons": missing})
            continue

        estimate = estimate_cost(config, questions, len(settings))
        if estimate["paid"] and not assume_confirmed:
            raise ConfirmationRequired(estimate)

        for setting in settings:
            tmp_obj = None
            try:
                if setting is not None:
                    chunking = {"chunk_size": setting[0], "chunk_overlap": setting[1]}
                    tmp_obj = tempfile.TemporaryDirectory(prefix="lab-eval-")
                    tmp_dir = Path(tmp_obj.name)
                    _temp_profile(
                        project_root, profile_name, chunking,
                        tmp_dir / "storage", config, tmp_dir,
                    )
                    result = _evaluate_setting(
                        profile_name, project_root, config, questions,
                        chunking, estimate, components_factory, tmp_dir=tmp_dir,
                    )
                else:
                    chunking = config.get("chunking", {})
                    result = _evaluate_setting(
                        profile_name, project_root, config, questions,
                        chunking, estimate, components_factory, tmp_dir=None,
                    )
            finally:
                if tmp_obj is not None:
                    tmp_obj.cleanup()

            out_dir = project_root / "eval" / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{profile_name}_{result['chunk_size']}_{result['chunk_overlap']}.json"
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            result["results_path"] = str(out_path)
            results.append(result)

    return {"results": results, "skipped": skipped, "questions_file": str(qpath)}


def format_summary(summary: dict) -> str:
    lines = []
    for r in summary["results"]:
        m = r["metrics"]
        correctness = "n/a" if m["correctness_rate"] is None else f"{m['correctness_rate']:.2f}"
        lines.append(
            f"{r['profile']} chunks={r['chunk_size']}/{r['chunk_overlap']} "
            f"hit_rate={m['hit_rate']:.2f} correctness={correctness} "
            f"avg_latency_ms={m['avg_latency_ms']:.0f} errors={m['errors']} "
            f"ingest_failures={m['ingestion_failures']}"
        )
    for s in summary["skipped"]:
        lines.append(f"Skipped {s['profile']}: {'; '.join(s['reasons'])}")
    return "\n".join(lines)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(prog="run_eval", description="Evaluate RAG profiles")
    parser.add_argument("profiles", nargs="+", help="Profile name(s) to evaluate")
    parser.add_argument("--sweep", action="store_true", help="Sweep chunk presets 400/50, 800/120, 1200/200")
    parser.add_argument("--max-questions", type=int, default=None, help="Cap questions per profile/setting")
    parser.add_argument("--questions", default="eval/questions.jsonl", help="Questions JSONL path")
    parser.add_argument("--yes", action="store_true", help="Confirm paid calls without prompting")
    args = parser.parse_args(argv)

    try:
        summary = run_evaluation(
            args.profiles, sweep=args.sweep, max_questions=args.max_questions,
            questions_path=args.questions, assume_confirmed=args.yes,
        )
    except ConfirmationRequired as e:
        est = e.estimate
        print(f"Estimated input tokens: {est['estimated_input_tokens']}, "
              f"output tokens: {est['estimated_output_tokens']}, "
              f"cost USD: {est['estimated_cost_usd']}")
        answer = input("Proceed with paid calls? [y/N] ")
        if answer.strip().lower() != "y":
            print("Aborted.")
            return 1
        summary = run_evaluation(
            args.profiles, sweep=args.sweep, max_questions=args.max_questions,
            questions_path=args.questions, assume_confirmed=True,
        )

    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
