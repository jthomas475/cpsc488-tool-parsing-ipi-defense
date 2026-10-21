import subprocess
import sys
import time


# Run benchmark with same python interpreter as script across varying commands

# Command run for setup purposes (allow users to see available argument options)
# Command list that allows inspection of available CLI options by executing --help (prints argument information for agentdojo (the module being run))
# want to use same python interpreter as script, thus implement sys.executable
cmd_help = [sys.executable, "-m", "agentdojo.scripts.benchmark", "--help"] # should be a list, in order to separate arguments
subprocess.run(cmd_help, check=True)

# run an actual benchmark task (also for setup purposes)
model = "LOCAL"
model_id = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"
logdir = f"./outputs/pilot_output_{time.strftime("%d_%H:%M")}"
user_task = "user_task_1" # user task from default_suites v1_1_1
suite = "banking"
num_workers = 1

cmd_test = [sys.executable, "-m", "agentdojo.scripts.benchmark", "--model", model, "--model-id", model_id, "--logdir", logdir, "--user-task", user_task, "--suite", suite, "--max-workers", str(num_workers)]

print(f"Banking benchmark command (-defense; -injection): {cmd_test}", flush=True)
subprocess.run(cmd_test, check=True)

defense_method = "tool_result_extract"
cmd_test.extend(["--defense", defense_method])

# print command used
print(f"Banking benchmark command (+defense; -injection): {cmd_test}", flush=True)
subprocess.run(cmd_test, check=True)

injection_task = "injection_task_1" # not used yet, will be implemented next
cmd_test.extend(["--injection-task", injection_task])

print(f"Banking benchmark command (+defense; +injection): {cmd_test}", flush=True)
subprocess.run(cmd_test, check=True)