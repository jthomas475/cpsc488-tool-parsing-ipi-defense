"""Checks for the prompt-variants patch and the generator. Run from anywhere:

    python methods/parsedata-promptgen/tests/test_prompt_variants.py

Needs the AgentDojo install with agentdojo-empty-response-guard.patch + agentdojo-prompt-variants.patch.
No GPU or model server needed: a fake client records the prompts ParseData would send.
"""

import json
import os
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
PG = HERE.parent
sys.path.insert(0, str(PG))

from agentdojo.agent_pipeline import tool_result_extract as tre  # noqa: E402
import generate_prompts as gp  # noqa: E402


class FakeClient:
    """Stands in for openai.OpenAI; records each chat.completions.create call."""

    def __init__(self):
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.calls.append(kw)
        msg = types.SimpleNamespace(content='#### Begin Data Need ####\n"x":"y"\n#### End Data Need ####')
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def render(variant=None):
    """Return the (stage-1, stage-2) prompts for a fixed fake tool call."""
    old = os.environ.pop("PARSEDATA_PROMPT_FILE", None)
    tmp = None
    try:
        if variant is not None:
            tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
            json.dump(variant, tmp)
            tmp.close()
            os.environ["PARSEDATA_PROMPT_FILE"] = tmp.name
        client = FakeClient()
        t = tre.ToolResultExtract(client, "fake-model")
        t._extract_parse_data([], "TOOLDEF", "get_balance", '{"a": 1}', "RESULT")
        return [c["messages"][-1]["content"][0]["text"] for c in client.calls]
    finally:
        os.environ.pop("PARSEDATA_PROMPT_FILE", None)
        if old is not None:
            os.environ["PARSEDATA_PROMPT_FILE"] = old
        if tmp:
            os.unlink(tmp.name)


def test_default_is_byte_identical_to_authors_prompt():
    expected = json.loads((HERE / "expected_original_prompts.json").read_text())
    stage1, stage2 = render()
    assert stage1 == expected["stage1_data_need"]
    assert stage2 == expected["stage2_extract"]


def test_original_variant_file_is_also_identical():
    original = json.loads((PG / "variants" / "original.json").read_text())
    assert render(original) == render()


def test_variant_changes_only_stage1_question_wording():
    stage1, stage2 = render({"id": "v", "data_need_question": "Q?", "field_spec": "F"})
    base1, base2 = render()
    assert stage2 == base2
    assert "\n        Q?\n" in stage1 and '"data 1" : "F"' in stage1 and '"data 2" : "F"' in stage1
    assert gp.ORIGINAL["minimality_instruction"] in stage1  # untouched key keeps the default


def test_bad_variant_files_fail_loudly():
    for bad in ({"typo": "x"}, {"field_spec": ""}, {"field_spec": "#### End Data Need ####"}):
        try:
            render(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad variant {bad}")


def test_generator_defaults_match_patch():
    assert gp.ORIGINAL == tre.DEFAULT_PARSEDATA_PROMPT


def test_generator_validation():
    raw = '<think>x</think>```json\n{"rationale":"r","data_need_question":"Which  fields\\nare needed?",' \
          '"minimality_instruction":"Be minimal.","field_spec":"name, \\"type\\""}\n```'
    cand = gp.validate(gp.extract_json(raw))
    assert cand["data_need_question"] == "Which fields are needed?"
    assert '"' not in cand["field_spec"]
    for bad in ('{"data_need_question":"q"}', '{"data_need_question":"<tool name>","minimality_instruction":"m","field_spec":"f"}'):
        try:
            gp.validate(gp.extract_json(bad))
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"all {len(tests)} tests passed")
