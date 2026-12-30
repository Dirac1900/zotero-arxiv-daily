"""Verify the requests through the real OpenAI SDK without calling providers."""
import json

import httpx
import pytest
from openai import OpenAI

from tests.canned_responses import make_sample_paper
from zotero_arxiv_daily.construct_email import render_email
from zotero_arxiv_daily.executor import build_paper_llm
from zotero_arxiv_daily.selection import select_papers


@pytest.fixture
def providers(config, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "official")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "backup")
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    config.llm.api.base_url = "https://api.siliconflow.cn/v1"
    config.llm.generation_kwargs = {"model": "deepseek-ai/DeepSeek-V4-Flash", "max_tokens": 512}
    config.llm.language = "Chinese"
    requests, errors = [], []

    def respond(request):
        body = json.loads(request.content)
        requests.append((request.url.host, request.headers["authorization"], body))
        if errors:
            return httpx.Response(errors.pop(0), json={"error": {"message": "context length"}})
        content = "结果\n\np < 0.01"
        if "picks" in body["messages"][0]["content"]:
            content = '{"picks":[{"id":2,"reason":"有相关理论结果"}]}'
        if "extracts affiliations" in body["messages"][0]["content"]:
            content = '["MIT"]'
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        def factory(**kwargs):
            return OpenAI(**kwargs, http_client=http, max_retries=0)

        monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", factory)
        yield config.llm, requests, errors


@pytest.mark.parametrize("status", [401, 402, 403])
def test_provider_switch_and_reset(providers, status):
    config, requests, errors = providers
    errors.append(status)
    llm = build_paper_llm(config)
    paper = make_sample_paper(full_text="word " * 10000 + "FINAL RESULT")
    assert paper.generate_tldr(llm, config) == "结果\n\np < 0.01"
    assert "结果<br><br>p &lt; 0.01" in render_email([paper])
    assert paper.generate_affiliations(llm, config) == ["MIT"]
    paper.generate_tldr(llm, config)
    paper.generate_tldr(build_paper_llm(config), config)
    official = ("api.deepseek.com", "Bearer official")
    backup = ("api.siliconflow.cn", "Bearer backup")
    assert [(host, key) for host, key, _ in requests] == [official, backup, backup, backup, official]
    assert requests[0][2]["messages"] == requests[1][2]["messages"]
    assert "FINAL RESULT" in requests[1][2]["messages"][1]["content"]
    for host, _, body in requests:
        assert "max_tokens" not in body and "max_completion_tokens" not in body
        if host == backup[0]:
            assert "thinking" not in body
            assert body["model"] == "deepseek-ai/DeepSeek-V4-Flash"
        else:
            assert body["model"] == "deepseek-flash"


def test_missing_official_key(providers, monkeypatch):
    config, requests, _ = providers
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    make_sample_paper().generate_tldr(build_paper_llm(config), config)
    assert requests[0][:2] == ("api.siliconflow.cn", "Bearer backup")
    assert "max_tokens" not in requests[0][2]


def test_overlong_paper_reads_all_sections_on_same_provider(providers):
    config, requests, errors = providers
    errors.append(400)
    paper = make_sample_paper(full_text="INTRO" + " text" * 10000 + "CONCLUSION")
    paper.generate_tldr(build_paper_llm(config), config)
    assert [r[0] for r in requests] == ["api.deepseek.com"] * 4
    prompts = [r[2]["messages"][1]["content"] for r in requests]
    assert prompts[1] + prompts[2] == paper.full_text
    assert "Evidence notes from all sections" in prompts[3]
    assert all("max_tokens" not in r[2] for r in requests)


def test_both_providers_reject_key(providers):
    config, requests, errors = providers
    errors.extend([401, 401])
    paper = make_sample_paper()
    assert paper.generate_tldr(build_paper_llm(config), config) == paper.abstract
    assert len(requests) == 2


def test_selection_and_review_share_provider_after_auth_failure(providers):
    config, requests, errors = providers
    errors.append(401)
    llm = build_paper_llm(config)
    papers = [make_sample_paper(title="first"), make_sample_paper(title="second")]
    selected = select_papers(papers, llm, 1)
    assert selected == [papers[1]]
    assert selected[0].selection_reason == "有相关理论结果"
    selected[0].generate_tldr(llm, config)
    assert [host for host, _, _ in requests] == ["api.deepseek.com"] + ["api.siliconflow.cn"] * 2
    assert all("max_tokens" not in body for _, _, body in requests)
    assert requests[0][2]["messages"] == requests[1][2]["messages"]
