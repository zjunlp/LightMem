import json

import pytest

from lightmem.memory.utils import clean_response


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("as_list", [False, True])
def test_preserve_code_in_memory(wrapped, as_list):
    rows = [{"memory": "try ```abc``` today"}]
    response = json.dumps(rows if as_list else {"data": rows})
    if wrapped:
        response = f"Result:\n```json\n{response}\n```"
    assert clean_response(response) == rows


def test_ignore_text_after_fenced_response():
    assert clean_response('```json\n[{"memory": "ok"}]\n```\nMore text') == [{"memory": "ok"}]


@pytest.mark.parametrize("response", ["not JSON", "```json\n[]", "```json\n[] extra\n```"])
def test_invalid_response(response):
    assert clean_response(response) == []
