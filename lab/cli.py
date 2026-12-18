"""labctl command-line interface (Phase 1+2)."""

import sys
import os
import argparse
from pathlib import Path

from lab.checks import check_python_version
from lab.installer import install_openai_langchain_chroma, install_profile, get_os_type, write_activation_cmd

def main():
    """Entry point for labctl command."""
    parser = argparse.ArgumentParser(prog="labctl", description="Multi-Agent RAG Lab CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # check command
    check_parser = subparsers.add_parser("check", help="Verify setup and report resolved settings")
    check_parser.add_argument("profile", help="Profile name to check")
    check_parser.add_argument("--profile-path", default="profiles", help="Path to profiles directory")

    # generate command
    generate_parser = subparsers.add_parser("generate", help="Generate pinned install.pip for a profile")
    generate_parser.add_argument("profile", help="Profile name to generate")
    generate_parser.add_argument("--profile-path", default="profiles", help="Path to profiles directory")

    # install command
    install_parser = subparsers.add_parser("install", help="Install a profile")
    install_parser.add_argument("profile", help="Profile name to install")
    install_parser.add_argument("--profile-path", default="profiles", help="Path to profiles directory")

    # ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents for a profile")
    ingest_parser.add_argument("profile", help="Profile name to ingest")
    ingest_parser.add_argument("--rebuild", action="store_true", help="Rebuild the entire index")
    ingest_parser.add_argument("--profile-path", default="profiles", help="Path to profiles directory")

    # run command
    run_parser = subparsers.add_parser("run", help="Run a profile's interactive question loop")
    run_parser.add_argument("profile", help="Profile name to run")
    run_parser.add_argument("--profile-path", default="profiles", help="Path to profiles directory")

    # evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Run evaluation for a profile")
    eval_parser.add_argument("profile", help="Profile name to evaluate")
    eval_parser.add_argument("--profile-path", default="profiles", help="Path to profiles directory")
    eval_parser.add_argument("--sweep", action="store_true", help="Sweep chunk presets 400/50, 800/120, 1200/200")
    eval_parser.add_argument("--max-questions", type=int, default=None, help="Cap questions evaluated")
    eval_parser.add_argument("--questions", default="eval/questions.jsonl", help="Questions JSONL path")
    eval_parser.add_argument("--yes", action="store_true", help="Confirm paid calls without prompting")

    args = parser.parse_args()

    # Phase 1 gate: enforce Python 3.14 before any commands
    py_ok, py_msg = check_python_version()
    if not py_ok:
        sys.stderr.write(f"ERROR: {py_msg}\n")
        sys.exit(1)

    # Basic validation
    if not args.command:
        parser.print_help()
        sys.exit(1)

    command = args.command
    profile = args.profile

    # check command
    if command == "check":
        from lab.checks import check_free_disk_space, count_files_per_type
        from lab.registry import check_profile
        is_valid, config, missing = check_profile(profile)
        docs_path = config.get("documents", {}).get("path", "documents")
        disk_ok, disk_msg = check_free_disk_space(docs_path if Path(docs_path).exists() else ".")
        if not disk_ok:
            missing = list(missing) + [disk_msg]
            is_valid = False
        print(f"Profile '{profile}': {'VALID' if is_valid else 'INVALID'}")
        print(f"  Python: {py_msg}")
        print(f"  Documents path: {docs_path}")
        print(f"  Types: {config.get('documents', {}).get('types', [])} "
              f"Recursive: {config.get('documents', {}).get('recursive', True)}")
        chunking = config.get("chunking", {})
        print(f"  Chunk size: {chunking.get('chunk_size', 800)} "
              f"Chunk overlap: {chunking.get('chunk_overlap', 120)}")
        print(f"  Storage root: {config.get('storage', {}).get('root', 'storage')}")
        counts = count_files_per_type(
            docs_path,
            config.get('documents', {}).get('types', []),
            config.get('documents', {}).get('recursive', True),
        )
        print("  Files per type: " + ", ".join(f"{t}={n}" for t, n in counts.items()))
        for item in missing:
            print(f"  - {item}")
        if not is_valid:
            sys.exit(1)

    elif command == "generate":
        try:
            from lab.generator import generate_profile
            result = generate_profile(profile)
        except Exception as e:
            sys.stderr.write(f"ERROR: generate failed: {e}\n")
            sys.exit(1)
        print(f"Generated {len(result['pins'])} pinned packages for '{profile}' "
              f"from {result['package_index']}")
        for pin in result["pins"]:
            print(f"  {pin}")

    elif command == "install":
        print(f"Installing profile: {profile}")
        results = install_profile(profile)
        if results["errors"] or not results["packages_installed"]:
            sys.stderr.write("ERROR: installation failed.\n")
            for err in results["errors"]:
                sys.stderr.write(f"  - {err}\n")
            sys.exit(1)
        print(f"  [Phase 1] Profile installed successfully.")
        activation = write_activation_cmd(results["venv_path"], results["os_type"])
        print(f"  Activate with: {activation}")

    elif command == "ingest":
        from lab.registry import check_profile, ingest_profile
        is_valid, config, missing = check_profile(profile)
        if not is_valid:
            print(f"Profile '{profile}': INVALID")
            for item in missing:
                print(f"  - {item}")
            sys.exit(1)
        print(f"Ingesting documents for profile: {profile}")
        try:
            report = ingest_profile(profile, rebuild=args.rebuild)
        except Exception as e:
            sys.stderr.write(f"ERROR: ingest failed: {e}\n")
            sys.exit(1)
        print(f"  Loaded: {len(report['loaded'])} file(s), "
              f"processed: {len(report['processed'])}, "
              f"unchanged: {len(report['unchanged'])}, "
              f"deleted: {len(report['deleted'])}")
        for entry in report["skipped"]:
            print(f"  Skipped: {entry['file']} ({entry['reason']})")
        for entry in report["failed"]:
            print(f"  Failed: {entry['file']} ({entry['reason']})")
        print(f"  Chunks added: {report['chunks']}")

    elif command == "run":
        from lab.registry import build_rag, check_profile
        is_valid, config, missing = check_profile(profile)
        if not is_valid:
            print(f"Profile '{profile}': INVALID")
            for item in missing:
                print(f"  - {item}")
            sys.exit(1)
        print(f"Running profile: {profile}")
        try:
            rag = build_rag(profile)
        except Exception as e:
            sys.stderr.write(f"ERROR: failed to load RAG system: {e}\n")
            sys.exit(1)
        from lab.ingest_state import load_ingest_state
        storage_root = Path(config.get("storage", {}).get("root", "storage"))
        if not storage_root.is_absolute():
            storage_root = Path(".") / storage_root
        _, chunk_meta = load_ingest_state(storage_root / profile / "ingest_state.json")
        chunking_now = config.get("chunking", {})
        if chunk_meta and (
            chunk_meta.get("chunk_size") != chunking_now.get("chunk_size", 800)
            or chunk_meta.get("chunk_overlap") != chunking_now.get("chunk_overlap", 120)
        ):
            print(f"Warning: stored index was built with chunk_size={chunk_meta.get('chunk_size')} "
                  f"chunk_overlap={chunk_meta.get('chunk_overlap')}; current settings differ. "
                  f"Run: labctl ingest {profile} --rebuild")
        print("Ask a question (empty line to exit).")
        while True:
            try:
                question = input("Question: ")
            except (EOFError, KeyboardInterrupt):
                break
            if not question.strip():
                break
            try:
                result = rag["orchestrator"].ask(question)
            except Exception as e:
                sys.stderr.write(f"ERROR: {e}\n")
                continue
            print(f"\nAnswer: {result['answer']}\n")
            for source in result["sources"]:
                print(f"  Source: {source['metadata'].get('source', '?')}")

    elif command == "evaluate":
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_eval", Path("eval") / "run_eval.py")
        run_eval = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_eval)
        try:
            summary = run_eval.run_evaluation(
                [profile], sweep=args.sweep, max_questions=args.max_questions,
                questions_path=args.questions, assume_confirmed=args.yes,
            )
        except run_eval.ConfirmationRequired as e:
            est = e.estimate
            print(f"Estimated input tokens: {est['estimated_input_tokens']}, "
                  f"output tokens: {est['estimated_output_tokens']}, "
                  f"cost USD: {est['estimated_cost_usd']}")
            answer = input("Proceed with paid calls? [y/N] ")
            if answer.strip().lower() != "y":
                print("Aborted.")
                sys.exit(1)
            summary = run_eval.run_evaluation(
                [profile], sweep=args.sweep, max_questions=args.max_questions,
                questions_path=args.questions, assume_confirmed=True,
            )
        print(run_eval.format_summary(summary))

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
