import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError

from tests.canned_responses import make_sample_paper
from zotero_arxiv_daily.selection import select_papers


def _picks(*ids):
    return json.dumps({"picks": [{"id": i, "reason": f"reason {i}"} for i in ids]})


@pytest.mark.parametrize("bad", [
    "bad JSON", "[]", _picks(1), _picks(1, 1), _picks(0, 2), _picks(1, 4),
    _picks(1, True), _picks(1, "2"), _picks(1, 2, 3),
    '{"picks":[{"id":1,"reason":"ok"},{"id":3,"reason":" "}]}',
])
def test_invalid_responses_keep_local_order_without_partial_reasons(bad):
    papers = [make_sample_paper(title=str(i)) for i in range(3)]
    responses = iter([bad, bad])
    selected = select_papers(papers, SimpleNamespace(complete=lambda _: next(responses)), 2)
    assert selected == papers[:2]
    assert all(p.selection_reason is None for p in papers)
    assert list(responses) == []


def test_invalid_response_then_valid_model_order():
    papers = [make_sample_paper(title=str(i)) for i in range(3)]
    responses = iter(["bad JSON", "```json\n" + _picks(3, 1) + "\n```"])
    selected = select_papers(papers, SimpleNamespace(complete=lambda _: next(responses)), 2)
    assert selected == [papers[2], papers[0]]
    assert [p.selection_reason for p in selected] == ["reason 3", "reason 1"]


def test_selection_outage_keeps_local_order():
    def offline(messages):
        raise APIConnectionError(request=httpx.Request("POST", "https://example.org"))
    papers = [make_sample_paper(title=str(i)) for i in range(7)]
    assert select_papers(papers, SimpleNamespace(complete=offline), 5) == papers[:5]


def test_no_candidates_does_not_call_api():
    assert select_papers([], None, 5) == []
