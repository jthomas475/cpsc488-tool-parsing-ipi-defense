# ParseData Pilot
Reproducing ParseData results reported in [Defense Against Indirect Prompt Injection via Tool Result Parsing](https://arxiv.org/abs/2601.04795)

## Overview
This directory contains code for reproducing the ParseData experiments using the authors’ tool-result-extract branch of
the agentdojo repository. In order to ensure proper setup, the pilot runs a single benchmark on a set of initial
arguments without defense or injection methods. After the initial run, defense is added and tested; injection attack
is evaluated with the added defense method.



## Setup
Python 3.12.2
Benchmark confugration: can see agentdojo benchmark argument options and information by running pilot.py
Dependency configuration:...

Note that, in order to run the simple benchmark task/test in pilot.py, need to have a local model
(models listed when using --help all require keys, thereby restricting their use in our case).
Thus, load a model from huggingface via the following steps:
1) Install the opensource software platform Ollama (see Linux installation instructions [here](https://ollama.com/download/linux)
2) Check it installed properly with 'ollama --version'
3) Start ollama with 'ollama serve', if not already running
4) Download 4-bit quantized Qwen2.5-3B model (or any other model of your choice - will need to update pilot.py. Could also implement argparse logic to allow for user input to bypass this) with the following command: 'ollama pull hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M'
5) Ensure model is available and able to produce responses via 'ollama list' followed by 'ollama run hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M "Generate a short sentence."'
6) Ensure agentdojo uses ollama's port via 'export LOCAL_LLM_PORT=11434'
7) Run ParseData pilot program 'python ./pilot.py'

## Status
Local setup and single-task validation are being finalized. Reproduction of the paper’s results has not yet been
established. Next steps include the following:
- complete a benign task using the local model
- expand to experimental settings selected for reproduction
- validate task execution with/without defense and injection attack 

