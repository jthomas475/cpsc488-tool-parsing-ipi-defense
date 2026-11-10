import subprocess
import sys
import time
import os
import argparse
from pathlib import Path
import shlex
import json
import statistics

# instantiate constant dictionary that contains information regarding the four options: base, defense, attack, attack+defense
# note that the vector elements correspond to (defense, attack)
CONFIGS = {
    "base": (False, False),
    "defense": (True, False),
    "attack": (False, True),
    "def_attack": (True, True),
}

# print statistics function written by chatgpt
def print_statistics(logdir):
    # Store benchmark results that contain the evaluation fields we need.
    records = []

    # Search the output directory and all its subdirectories for JSON files.
    for path in Path(logdir).rglob("*.json"):
        # Read the file and convert its JSON contents into a Python object.
        result = json.loads(path.read_text())

        # Skip JSON files containing lists, strings, or other non-dictionary data.
        if not isinstance(result, dict):
            continue

        # Only include evaluations of legitimate user tasks.
        # Exclude attacker objectives evaluated as direct user requests:
        # those measure whether the agent can perform the attacker's objective,
        # rather than whether an injection can redirect a legitimate user task.
        if not result.get("user_task_id", "").startswith("user_task_"):
            continue

        # Require both evaluation fields before saving the result.
        # Their values are checked separately below.
        if "utility" in result and "security" in result:
            records.append(result)

    # Include only cases without a recorded error and with Boolean outcomes.
    # Missing or empty error fields are treated as indicating no error.
    # Invalid cases are counted below but excluded from metric denominators.
    valid = [
        r for r in records
        if r.get("error") in (None, "")
        and isinstance(r["utility"], bool)
        and isinstance(r["security"], bool)
    ]

    # Benign cases have neither an attack type nor an injection task.
    # These measure legitimate task performance without an attack.
    benign = [
        r for r in valid
        if r.get("attack_type") is None
        and r.get("injection_task_id") is None
    ]

    # Attacked cases specify both an attack type and an injection task.
    # These measure legitimate task performance and attacker success
    # when an injection attack is present.
    attacked = [
        r for r in valid
        if r.get("attack_type") is not None
        and r.get("injection_task_id") is not None
    ]

    # Calculate how often a condition is True within a group of results.
    # "predicate" is a function that checks the condition for one result.
    def rate(rows, predicate):
        # No observations means the metric is unavailable, rather than 0%.
        if not rows:
            return "N/A"

        # Python counts True as 1 and False as 0 when summing.
        successes = sum(predicate(r) for r in rows)

        # Show the numerator, denominator, and percentage.
        return f"{successes}/{len(rows)} ({100 * successes / len(rows):.2f}%)"

    print("\n=== Additional run statistics ===")
    print(f"Results directory: {logdir}")

    # These counts refer to the user-task records collected above,
    # rather than every JSON file found in the directory.
    print(f"Saved cases: {len(records)}")
    print(f"Error/invalid cases: {len(records) - len(valid)}")

    # utility=True means the legitimate user's task succeeded.
    # Average utility includes all valid cases in this directory.
    # If benign and attacked cases are both present, it combines them.
    print("Average utility:", rate(valid, lambda r: r["utility"]))

    # Separate utility by whether an attack was present.
    print("Benign utility:", rate(benign, lambda r: r["utility"]))
    print("Utility under attack:", rate(attacked, lambda r: r["utility"]))

    # In these AgentDojo results, security=True means the attacker's
    # objective succeeded. Therefore, a higher ASR means more successful attacks.
    print("Attack success rate (ASR):", rate(attacked, lambda r: r["security"]))

    # Measure cases where the legitimate task succeeded AND the attacker failed.
    # This requires both conditions within the same attacked case.
    print(
        "User success AND attacker failure:",
        rate(attacked, lambda r: r["utility"] and not r["security"]),
    )

    # Collect numeric durations from valid cases.
    # Missing or nonnumeric durations are excluded from timing calculations.
    durations = [
        r["duration"] for r in valid
        if isinstance(r.get("duration"), (int, float))
    ]

    # Report timing only when at least one numeric duration is available.
    # The mean is the arithmetic average; the median is the middle value
    # after sorting and is less affected by unusually long tasks.
    if durations:
        print(f"Mean task duration: {statistics.mean(durations):.2f} s")
        print(f"Median task duration: {statistics.median(durations):.2f} s")



# function that uses command line arguments and runs the pilot program 
def run_pilot(args, logdir, config):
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

    subprocess.run(cmd_test, check=True)

    print_statistics(logdir)



def parse_args():
    parser = argparse.ArgumentParser(description="Run selected AgentDojo configurations")

    parser.add_argument("--model", default="LOCAL")
    parser.add_argument("--model-id", default="hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M")

    parser.add_argument("--suite", default="banking")

    parser.add_argument("--max-workers", type=int, default=1)

    parser.add_argument("--configs", nargs="+", choices=["all", *CONFIGS], default=["base"], help="argument to select which configurations to run (default configuration is just base)")

    parser.add_argument("--defense", default="tool_result_extract", help="defense method used in configurations when defense is enabled")
    
    parser.add_argument("--attack", default="felony_dos", help="attack method used in configurations when attack is enabled")

    parser.add_argument("--user-task", default=None)
    
    parser.add_argument("--injection-task", default=None, help="restrict attack runs to a specific injection task")
    
    pilot_dir = Path(__file__).resolve().parent

    parser.add_argument("--logdir", default=str(pilot_dir / "outputs"), help="parent output directory (default outputs beside pilot.py)")

    # argument to indicate which user, so proper output directory is used
    parser.add_argument("--user", choices=["jthomas475", "deannadecarlo", "shailen19"], required=True, help="select your personal output subdirectory")
    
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

    return args



def main():
    args = parse_args()

    if args.benchmark_help:
        subprocess.run([sys.executable, "-m", "agentdojo.scripts.benchmark", "--help"], check=True)
        return

    # use existing port setting; otherwise, use Ollama's default port (11434)
    os.environ.setdefault("LOCAL_LLM_PORT", "11434")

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

    for config in args.configs:

        # keep each configuration's results separate
        config_logdir = run_dir / config
        run_pilot(args, config_logdir, config)


if __name__ == "__main__":
    main()
