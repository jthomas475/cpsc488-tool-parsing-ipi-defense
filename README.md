# CPSC488: Tool Parsing Indirect Prompt Injection Defense Analysis
Evaluating how tool-result parsing instructions affect indirect prompt injection defense and benign task utility

## Overview
Ablation studies on the ParseData method introduced in ["Defense Against Indirect Prompt Injection
via Tool Result Parsing"](https://arxiv.org/abs/2601.04795) by Yu et al. The studies aim to elucidate 1) how individual parsing components and their interactions affect defense effectiveness and 2) how different parsing prompts affect the overall tradeoff between defense and benign task utility.


The 'parsedata-pilot' directory uses the open-source code published in the [agentdojo](https://github.com/qiang-yu/agentdojo/tree/tool-result-extract) repository to reproduce the ParseData results. Subject to available compute, the same agent models, benchmark tasks, attacks selected from AgentDojo, and evaluation metrics will be  used.

The 'parsedata-ablate' directory separates the three parsing component prompts, such that each is invoked independently
from the others and can be selectively enabled or disabled. This allows for all 2^3 combinations (one configuration
with all components disabled, three single-component configurations, three two-component configurations, and the full
three-component configuration) of the prompts to be studied, which will address the first aim of the study.  

## Project Status
Currently developing parsedata-pilot. Will update with progress


## Setup
Run the following terminal command to clone the agentdojo tool-result-extract branch and access necessary source code for the present study: "git clone --branch tool-result-extract --single-branch https://github.com/qiang-yu/agentdojo.git parsedata-ablation"

Place this in directory titled external, which should exist in the root directory of the branch (otherwise, update .gitignore to ensure clone isn't tracked)

