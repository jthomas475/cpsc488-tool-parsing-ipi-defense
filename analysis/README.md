# Analysis

Notebooks that produce every number, table, and figure in our report.

- `01_final_reproduction.ipynb`: No Defense vs ParseData compared our qwen3-32b-AWQ to the paper's qwen3-32b results, a per-suite total runs breakdown, and example attacks.
- `02_final_ablation_eval.ipynb`: the ablation evaluation: data checks, BU/UA/ASR for each test, and McNemar tests comparing each ablation, along with a second Full run to Full ParseData.
- `03_latex_tables.ipynb`: generates the latex tables and the highlighted DataParse prompt object for the report.

The result folders are not in this repo (thousands of JSON files). The notebooks expect them one level up from this folder:
`full_qwen_output/`, `ablation_output/`, `ablation_run2_output/`.

`03_latex_tables.ipynb` reads the authors' original prompt from `tool_result_extract.py` from `../src/parsedata-agentdojo/src/agentdojo/agent_pipeline/` to build the DataParse object seen in the report.
