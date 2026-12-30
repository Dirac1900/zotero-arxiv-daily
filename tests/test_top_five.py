"""Check download order without using arXiv, model APIs, or SMTP."""
import json

import numpy as np
import pytest

from tests.canned_responses import make_sample_corpus
from zotero_arxiv_daily.executor import Executor
from zotero_arxiv_daily.llm import PaperLLM
from zotero_arxiv_daily.retriever import arxiv_retriever as arxiv


@pytest.mark.parametrize("count, picks", [
    (152, [30, 4, 27, 9, 2]),
    (12, [6, 1, 5, 10, 12]),
    (3, [2, 3, 1]),
])
def test_only_ranked_winners_reach_download_and_review(config, monkeypatch, tmp_path, count, picks):
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)
    config.executor.reranker = "local"
    inputs = [
        arxiv.ArxivFeedResult(f"title {i}", [], f"abstract {i}", f"pdf/{i}", f"abs/{i}", str(i))
        for i in range(count)
    ]
    downloads, calls, emails, batches = [], [], [], []
    corpus = make_sample_corpus(1)

    def similarity(abstracts, library):
        assert downloads == calls == []
        assert abstracts == [item.summary for item in inputs]
        assert library == [corpus[0].abstract]
        return np.linspace(0, 1, count).reshape(-1, 1)

    def extract(item):
        downloads.append(item.paper_id)
        return "body " * 6000 + f"END {item.paper_id}"

    def complete(messages):
        if not batches:
            assert not downloads
            candidates = json.loads(messages[1]["content"])
            batches.append(candidates)
            return json.dumps({"picks": [
                {"id": i, "reason": f"理由 <{i}>"} for i in picks
            ]})
        calls.append(messages[1]["content"])
        return '["MIT"]' if "extracts affiliations" in messages[0]["content"] else "review"

    monkeypatch.setattr(arxiv, "extract_text_from_html", extract)
    monkeypatch.setattr("zotero_arxiv_daily.executor.build_paper_llm", lambda _: PaperLLM(None, {}))
    monkeypatch.setattr("zotero_arxiv_daily.executor.send_email", lambda cfg, html: emails.append(html))
    executor = Executor(config)
    monkeypatch.setattr(executor.llm, "complete", complete)
    monkeypatch.setattr(executor, "fetch_zotero_corpus", lambda: corpus)
    monkeypatch.setattr(executor.retrievers["arxiv"], "_retrieve_raw_papers", lambda: inputs)
    monkeypatch.setattr(executor.reranker, "get_similarity_score", similarity)
    executor.run()

    shortlist = list(reversed(inputs))[:30]
    assert len(batches) == 1
    assert [c["abstract"] for c in batches[0]] == [p.summary for p in shortlist]
    assert [c["id"] for c in batches[0]] == list(range(1, len(shortlist) + 1))
    assert all(set(c) == {"id", "title", "abstract", "zotero_similarity"} for c in batches[0])
    winners = [shortlist[i - 1] for i in picks]
    assert downloads == [p.paper_id for p in winners]
    assert len(calls) == 2 * len(winners)
    assert [prompt.split("END ")[-1] for prompt in calls[::2]] == downloads
    assert len(emails) == 1 and emails[0].count("title ") == len(winners)
    assert emails[0].count("入选理由") == len(winners)
    positions = [emails[0].index(f"理由 &lt;{i}&gt;") for i in picks]
    assert positions == sorted(positions)


@pytest.mark.parametrize("tex", ["source text", None])
def test_full_text_fallbacks_only_after_selection(config, monkeypatch, tex):
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)
    events = []
    for name, value in [("html", "  "), ("pdf", None), ("tar", tex)]:
        monkeypatch.setattr(arxiv, f"extract_text_from_{name}",
                            lambda item, name=name, value=value: events.append(name) or value)
    retriever = arxiv.ArxivRetriever(config)
    paper = retriever.convert_to_paper(arxiv.ArxivFeedResult("title", [], "abstract", "pdf", "url", "1"))
    assert not events and paper.full_text is None
    retriever.load_full_text(paper)
    assert events == ["html", "pdf", "tar"]
    assert paper.full_text == tex and paper.abstract == "abstract"
