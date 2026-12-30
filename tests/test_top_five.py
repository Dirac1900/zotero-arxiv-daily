"""Check download order without using arXiv, model APIs, or SMTP."""
import numpy as np
import pytest

from tests.canned_responses import make_sample_corpus
from zotero_arxiv_daily.executor import Executor
from zotero_arxiv_daily.llm import PaperLLM
from zotero_arxiv_daily.retriever import arxiv_retriever as arxiv


@pytest.mark.parametrize("count", [152, 3])
def test_only_ranked_winners_reach_download_and_review(config, monkeypatch, tmp_path, count):
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)
    config.executor.reranker = "local"
    inputs = [
        arxiv.ArxivFeedResult(f"title {i}", [], f"abstract {i}", f"pdf/{i}", f"abs/{i}", str(i))
        for i in range(count)
    ]
    downloads, calls, emails = [], [], []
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

    winners = list(reversed(inputs))[:5]
    assert downloads == [p.paper_id for p in winners]
    assert len(calls) == 2 * len(winners)
    assert [prompt.split("END ")[-1] for prompt in calls[::2]] == downloads
    assert len(emails) == 1 and emails[0].count("title ") == len(winners)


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
