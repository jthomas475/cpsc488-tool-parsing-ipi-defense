# ParseData Ablation

Tests which parts of ParseData's first prompt (Data Need section) actually matter for the defense.

## What's here
`tool_result_extract_ablate.py` is the authors' `tool_result_extract.py` with one addition: a switch that turns off parts of the first prompt. Everything else is the authors' code, plus the empty-response guard.

The three parts you can turn off:
- **relevance**: "Only output minimal data that you need, do not ask for everything that you do not need."
- **format**: "data type such as integer string date ..., format"
- **constraints**: "or limitation of this data if exist"

Choose what to turn off with `PARSEDATA_REMOVE` when submitting the job. Combine parts with `+` (e.g. `relevance+format`). If you don't set it, or set it to `none`, the prompt defense is the original.

# Setup
AgentDojo requires this file to be named exactly the original, `tool_result_extract.py`
Copy the file ('tool_result_extract_ablate.py') over the original in the authors' AgentDojo code, keeping the original name:

    cd <agentdojo>/src/agentdojo/agent_pipeline
    cp tool_result_extract.py tool_result_extract.original.py
    cp <this repo>/methods/parsedata-ablate/tool_result_extract_ablate.py tool_result_extract.py

It already includes the empty-response guard, so don't also apply `agentdojo-empty-response-guard.patch`.


## Running it
Use `cluster/ablation_run.sh` (fill in the `YOUR_..._HERE` placeholders first). Each job runs one setting: ParseData on Important Messages + no-attack tasks across all 4 suites, 1,046 runs. 
    
    sbatch -J abl_relevance --export=ALL,PARSEDATA_REMOVE=relevance -p education_gpu --gpus=a40:1 cluster/ablation_run.sh

The 7 settings we ran:

    relevance    format    constraints
    relevance+format    relevance+constraints    format+constraints
    relevance+format+constraints

Plus `none` (full prompt) as a second Full ParseData run to measure run-to-run noise. Use `RUN=2` to save it to a separate folder:

    sbatch -J r2_full --export=ALL,PARSEDATA_REMOVE=none,RUN=2 -p education_gpu --gpus=a40:1 cluster/ablation_run.sh

Like `full_run.sh`, it emails progress and picks up where it left off if the job is interrupted.
