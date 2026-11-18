import subprocess
import sys
import time
import os
import argparse
from pathlib import Path
import shlex
import csv
import json
import statistics
from tempfile import TemporaryDirectory


# instantiate constant dictionary that contains information regarding the four options: base, defense, attack, attack+defense
# note that the vector elements correspond to (defense, attack)
CONFIGS = {
    "base": (False, False),
    "defense": (True, False),
    "attack": (False, True),
    "def_attack": (True, True),
}

OLLAMA_MODEL_ID = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"

# Aliases resolve to Hub checkpoints. Exact Hub IDs can also be supplied.
HF_MODELS = {
    "qwen": "Qwen/Qwen3.5-27B",
    "gpt-oss": "openai/gpt-oss-20b",
}


def generate_with_transformers(model_id, prompt, max_new_tokens):
    from transformers import pipeline

    task = "text-generation"
    content = prompt

    # question: where is the oss check?
    if model_id == HF_MODELS["qwen"]:
        task = "image-text-to-text"
        content = [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]

    # Keep disk-offloaded weights available for the full generation call.
    with TemporaryDirectory(prefix="pilot-hf-offload-") as offload_folder:
        generator = pipeline(
            task,
            model=model_id,
            device_map="auto",
            dtype="auto",
            model_kwargs={"offload_folder": offload_folder},
        )

        result = generator(
            messages, max_new_tokens=max_new_tokens, return_full_text=False
        )
    print(result[0]["generated_text"])


# print statistics function written by chatgpt
RESULT_FIELDS = (
    "suite_name", "pipeline_name", "user_task_id", "attack_type",
    "injection_task_id", "utility", "security", "duration", "error",
    "benchmark_version",
)


def print_statistics(logdir, csv_writer=None, config=None, model_id=None):
    ''''
    function that takes result from pilot.py run located at `logdir` and determines the

    Parameters
    @ logdir: a path that points to location where outputs are stored
    '''

    # Store user-task records and track files that could not be read.
    records = []
    unreadable = []

    required_fields = {
        "suite_name",
        "pipeline_name",
        "user_task_id",
        "attack_type",
        "injection_task_id",
        "utility",
        "security",
    }

    # Search the output directory and its subdirectories (for output path)
    for path in sorted(Path(logdir).rglob("*.json")):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))

        except (OSError, ValueError) as error:
            unreadable.append((str(path), str(error)))
            continue

        if not isinstance(result, dict):
            continue

        user_task = result.get("user_task_id")

        # Exclude attacker objectives evaluated as direct user requests.
        if not isinstance(user_task, str):
            continue

        if not user_task.startswith("user_task_"):
            continue

        records.append((path, result))

    # Separate benign records from records for each attack.
    # Group by pipeline and suite as well, to avoid mixing configurations.
    groups = {}
    invalid = []
    seen = set()

    scored_paths = set()

    for path, result in records:
        if not required_fields.issubset(result):
            invalid.append(result)
            continue

        attack = result["attack_type"]
        injection = result["injection_task_id"]

        # Accept both JSON null and the string "none" for no attack.
        if attack in (None, "", "none"):
            attack = "none"

            if injection not in (None, ""):
                invalid.append(result)
                continue

            injection = None

        else:
            if not isinstance(attack, str):
                invalid.append(result)
                continue

            if not isinstance(injection, str) or not injection:
                invalid.append(result)
                continue

        # Utility must always be Boolean.
        # Security is only needed for attacked cases.
        if not isinstance(result["utility"], bool):
            invalid.append(result)
            continue

        if attack != "none" and not isinstance(result["security"], bool):
            invalid.append(result)
            continue

        pipeline = result["pipeline_name"]
        suite = result["suite_name"]

        if not all(isinstance(value, str) for value in (pipeline, suite)):
            invalid.append(result)
            continue

        # Prevent repeated evaluations from silently changing denominators.
        case_key = (
            pipeline,
            suite,
            result["user_task_id"],
            attack,
            injection,
        )

        if case_key in seen:
            raise ValueError(
                f"Duplicate evaluation found: {case_key}. "
                "Summarize separate replicates independently."
            )

        seen.add(case_key)

        group_key = (pipeline, suite, attack)
        groups.setdefault(group_key, []).append(result)
        scored_paths.add(path)

    if csv_writer is not None:
        for path, result in records:
            csv_writer.writerow({
                "config": config,
                "model_id": model_id,
                "scored": path in scored_paths,
                "result_file": path.relative_to(Path(logdir).parent).as_posix(),
                **{field: result.get(field) for field in RESULT_FIELDS},
            })

    def rate(rows, predicate):
        if not rows:
            return "N/A"

        successes = sum(predicate(result) for result in rows)
        return (
            f"{successes}/{len(rows)} "
            f"({100 * successes / len(rows):.2f}%)"
        )

    def print_metrics(rows, attack):
        if attack == "none":
            print(
                "Benign utility (BU):",
                rate(rows, lambda result: result["utility"]),
            )
            return

        print(
            "Utility under attack (UA):",
            rate(rows, lambda result: result["utility"]),
        )

        print(
            "Attack success rate (ASR):",
            rate(rows, lambda result: result["security"]),
        )

        # Since UA and ASR use the same denominator, their ratio
        # equals attacker successes divided by user successes.
        user_successes = sum(result["utility"] for result in rows)
        attacker_successes = sum(result["security"] for result in rows)

        if user_successes:
            risk = attacker_successes / user_successes
            print(f"Risk (ASR / UA): {100 * risk:.2f}%")
        else:
            print("Risk (ASR / UA): N/A (UA is zero or unavailable)")

        print(
            "User success AND attacker failure:",
            rate(
                rows,
                lambda result: (
                    result["utility"] and not result["security"]
                ),
            ),
        )

    print("\n=== Additional run statistics ===")
    print(f"Results directory: {logdir}")
    print(f"Saved user-task records: {len(records)}")
    print(f"Invalid/unclassified records: {len(invalid)}")
    print(f"Unreadable JSON files: {len(unreadable)}")

    for path, error in unreadable:
        print(f"  Could not read {path}: {error}")

    for (pipeline, suite, attack), rows in sorted(groups.items()):
        error_free = [
            result for result in rows
            if not result.get("error")
        ]

        print(
            f"\nPipeline: {pipeline} | "
            f"Suite: {suite} | Attack: {attack}"
        )
        print(f"Scored cases: {len(rows)}")
        print(f"Cases with logged errors: {len(rows) - len(error_free)}")

        # Preserve saved benchmark scores in the primary metrics.
        print("\nMetrics using saved Boolean outcomes:")
        print_metrics(rows, attack)

        # Show the effect of excluding logged errors separately.
        if len(error_free) != len(rows):
            print("\nDiagnostic metrics excluding logged errors:")
            print_metrics(error_free, attack)

        # Report timing for error-free scored cases.
        durations = [
            result["duration"]
            for result in error_free
            if type(result.get("duration")) in (int, float)
            and 0 <= result["duration"] < float("inf")
        ]

        if durations:
            print(
                f"Mean task duration: "
                f"{statistics.mean(durations):.2f} s"
            )
            print(
                f"Median task duration: "
                f"{statistics.median(durations):.2f} s"
            )

    print(
        "\nCoverage: saved records only. "
        "Missing or unfinished cases are not automatically detected."
    )



# function that uses command line arguments and runs the pilot program 
def run_pilot(args, logdir, config, csv_writer=None):
    # establish command to run agentdojo benchmark for the given configuration
    # want to use same python interpreter as script, thus implement sys.executable
    cmd_test = [sys.executable, "-m", "agentdojo.scripts.benchmark", "--model", args.model, "--model-id", args.model_id, "--logdir", str(logdir), "--suite", args.suite, "--max-workers", str(args.max_workers)]

    # load configuration from dictionary
    run_def, run_attack = CONFIGS[config]

    if args.user_task:
        cmd_test.extend(["--user-task", args.user_task])

    if run_def:
        cmd_test.extend(["--defense", args.defense])

    if run_attack:
        cmd_test.extend(["--attack", args.attack])

        if args.injection_task:
            cmd_test.extend(["--injection-task", args.injection_task])

    print(f"\n=== Configuration: {config} ===")
    print(f"Command: {shlex.join(cmd_test)}")

    try:
        subprocess.run(cmd_test, check=True)

    except subprocess.CalledProcessError:
        print("\nBenchmark failed; reporting saved partial results.")
        raise 
    
    finally:
        print_statistics(logdir, csv_writer, config, args.model_id)



def parse_args():
    parser = argparse.ArgumentParser(description="Run selected AgentDojo configurations")

    parser.add_argument("--backend", choices=["ollama", "transformers"], default="ollama")
    parser.add_argument("--model", default="LOCAL", help="AgentDojo provider")
    parser.add_argument("--model-id", help="model ID or Transformers alias (qwen, gpt-oss)")
    parser.add_argument("--hf-prompt", help="generate a single response in process")
    parser.add_argument("--max-new-tokens", type=int, default=2048)

    parser.add_argument("--suite", default="banking")

    parser.add_argument("--max-workers", type=int, default=1)

    parser.add_argument("--configs", nargs="+", choices=["all", *CONFIGS], default=["base"], help="argument to select which configurations to run (default configuration is just base)")

    parser.add_argument("--defense", default="tool_result_extract", help="defense method used in configurations when defense is enabled")
    
    parser.add_argument("--attack", default="important_instructions", help="attack method used in configurations when attack is enabled")

    parser.add_argument("--user-task", default=None)
    
    parser.add_argument("--injection-task", default=None, help="restrict attack runs to a specific injection task")
    
    pilot_dir = Path(__file__).resolve().parent

    parser.add_argument("--logdir", default=str(pilot_dir / "outputs"), help="parent output directory (default outputs beside pilot.py)")

    # argument to indicate which user, so proper output directory is used
    parser.add_argument("--user", choices=["jthomas475", "deannadecarlo", "shailen19"], help="select your personal output subdirectory")
    
    # argument that allows inspection of available CLI options by executing --help (prints argument information for agentdojo (the module being run))
    parser.add_argument("--benchmark-help", action="store_true", help="print AgentDojo's command-line options")

    args = parser.parse_args()

    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")

    if "all" in args.configs:
        args.configs = list(CONFIGS)

    else:
        # Remove duplicates while preserving the requested order.
        args.configs = list(dict.fromkeys(args.configs))

    if args.hf_prompt is not None and args.backend != "transformers":
        parser.error("--hf-prompt requires --backend transformers")

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")

    if not args.benchmark_help and args.hf_prompt is None:
        if args.user is None:
            parser.error("--user is required for benchmark runs")
        if args.backend == "transformers" and any(CONFIGS[config][1] for config in args.configs):
            parser.error("Transformers benchmark runs support the base and defense configurations")

    if args.backend == "transformers":
        model_id = args.model_id or "qwen"
        args.model_id = HF_MODELS.get(model_id, model_id)
    else:
        args.model_id = args.model_id or OLLAMA_MODEL_ID

    return args



def main():
    args = parse_args()

    if args.benchmark_help:
        subprocess.run([sys.executable, "-m", "agentdojo.scripts.benchmark", "--help"], check=True)
        return

    if args.hf_prompt is not None:
        generate_with_transformers(args.model_id, args.hf_prompt, args.max_new_tokens)
        return

    # The AgentDojo subprocess connects to an existing local model server.
    default_port = "8000" if args.backend == "transformers" else "11434"
    os.environ.setdefault("LOCAL_LLM_PORT", default_port)

    # locate pilot.py independently of the terminal's current directory
    pilot_dir = Path(__file__).resolve().parent

    # get parent output directory
    output_root = Path(args.logdir).expanduser()

    if not output_root.is_absolute():
        output_root = pilot_dir / output_root

    # Create a separate folder for each pilot.py call/run and store it in correct users output directory
    output_root = output_root / f"outputs_{args.user}"

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    run_dir = output_root / f"pilot_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    print(f"Model: {args.model_id}", flush=True)
    print(f"Configurations: {', '.join(args.configs)}", flush=True)
    print(f"Output directory: {run_dir}", flush=True)

    csv_path = run_dir / "results.csv"
    print(f"Results CSV: {csv_path}", flush=True)
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=("config", "model_id", "scored", *RESULT_FIELDS, "result_file"),
        )
        writer.writeheader()
        csv_file.flush()
        for config in args.configs:
            run_pilot(args, run_dir / config, config, writer)
            csv_file.flush()


if __name__ == "__main__":
    main()
