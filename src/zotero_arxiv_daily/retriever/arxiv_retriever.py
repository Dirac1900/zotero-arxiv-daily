from .base import BaseRetriever, register_retriever
from dataclasses import dataclass
from functools import partial
import arxiv
from arxiv import Result as ArxivResult
from ..protocol import Paper
from ..utils import extract_markdown_from_pdf, extract_tex_code_from_tar
from tempfile import TemporaryDirectory
import feedparser
import multiprocessing
import os
from queue import Empty
from typing import Any, Callable, TypeVar
from loguru import logger
import requests

T = TypeVar("T")

DOWNLOAD_TIMEOUT = (10, 60)
PDF_EXTRACT_TIMEOUT = 180
TAR_EXTRACT_TIMEOUT = 180


@dataclass(frozen=True)
class ArxivFeedAuthor:
    name: str


@dataclass(frozen=True)
class ArxivFeedResult:
    title: str
    authors: list[ArxivFeedAuthor]
    summary: str
    pdf_url: str
    entry_id: str
    paper_id: str

    def source_url(self) -> str:
        return f"https://arxiv.org/e-print/{self.paper_id}"


ArxivPaperResult = ArxivResult | ArxivFeedResult


def _feed_entry_to_result(entry: Any) -> ArxivFeedResult:
    paper_id = entry.id.removeprefix("oai:arXiv.org:")
    summary = entry.get("summary", "")
    _, marker, abstract = summary.partition("Abstract:")
    if marker:
        summary = abstract.strip()

    author_names = [
        name.strip()
        for name in entry.get("author", "").split(",")
        if name.strip()
    ]
    authors = [ArxivFeedAuthor(name=name) for name in author_names]
    entry_id = entry.get("link", f"https://arxiv.org/abs/{paper_id}")

    return ArxivFeedResult(
        title=entry.title,
        authors=authors,
        summary=summary,
        pdf_url=f"https://arxiv.org/pdf/{paper_id}",
        entry_id=entry_id,
        paper_id=paper_id,
    )


def _download_file(url: str, path: str) -> None:
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        with open(path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)


def _run_in_subprocess(
    result_queue: Any,
    func: Callable[..., T | None],
    args: tuple[Any, ...],
) -> None:
    try:
        result_queue.put(("ok", func(*args)))
    except Exception as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _run_with_hard_timeout(
    func: Callable[..., T | None],
    args: tuple[Any, ...],
    *,
    timeout: float,
    operation: str,
    paper_title: str,
) -> T | None:
    start_methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in start_methods else start_methods[0])
    result_queue = context.Queue()
    process = context.Process(target=_run_in_subprocess, args=(result_queue, func, args))
    process.start()

    try:
        status, payload = result_queue.get(timeout=timeout)
    except Empty:
        if process.is_alive():
            process.kill()
        process.join(5)
        result_queue.close()
        result_queue.join_thread()
        logger.warning(f"{operation} timed out for {paper_title} after {timeout} seconds")
        return None

    process.join(5)
    result_queue.close()
    result_queue.join_thread()

    if status == "ok":
        return payload

    logger.warning(f"{operation} failed for {paper_title}: {payload}")
    return None


def _extract_text_from_pdf_worker(pdf_url: str) -> str:
    with TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "paper.pdf")
        _download_file(pdf_url, path)
        return extract_markdown_from_pdf(path)


def _extract_text_from_html_worker(html_url: str) -> str | None:
    import trafilatura

    downloaded = trafilatura.fetch_url(html_url)
    if downloaded is None:
        raise ValueError(f"Failed to download HTML from {html_url}")
    text = trafilatura.extract(downloaded, include_comments=False, include_tables=True)
    if not text:
        raise ValueError(f"No text extracted from {html_url}")
    return text


def _extract_text_from_tar_worker(source_url: str, paper_id: str) -> str | None:
    with TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "paper.tar.gz")
        _download_file(source_url, path)
        file_contents = extract_tex_code_from_tar(path, paper_id)
        if not file_contents or "all" not in file_contents:
            raise ValueError("Main tex file not found.")
        return file_contents["all"]


@register_retriever("arxiv")
class ArxivRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        if self.config.source.arxiv.category is None:
            raise ValueError("category must be specified for arxiv.")

    def _retrieve_raw_papers(self) -> list[ArxivPaperResult]:
        query = '+'.join(self.config.source.arxiv.category)
        include_cross_list = self.config.source.arxiv.get("include_cross_list", False)
        feed = feedparser.parse(f"https://rss.arxiv.org/atom/{query}")
        if 'Feed error for query' in feed.feed.get("title", ""):
            raise Exception(f"Invalid ARXIV_QUERY: {query}.")
        if feed.get("bozo") and not feed.entries:
            raise Exception(f"Failed to fetch arXiv RSS feed: {feed.get('bozo_exception')}")

        allowed_announce_types = {"new", "cross"} if include_cross_list else {"new"}
        entries = [
            entry
            for entry in feed.entries
            if entry.get("arxiv_announce_type", "new") in allowed_announce_types
        ]
        if self.config.executor.debug:
            entries = entries[:10]

        logger.info(f"Loaded {len(entries)} papers directly from the arXiv RSS feed")
        return [_feed_entry_to_result(entry) for entry in entries]

    def convert_to_paper(self, raw_paper: ArxivPaperResult) -> Paper:
        title = raw_paper.title
        authors = [a.name for a in raw_paper.authors]
        abstract = raw_paper.summary
        pdf_url = raw_paper.pdf_url
        return Paper(
            source=self.name,
            title=title,
            authors=authors,
            abstract=abstract,
            url=raw_paper.entry_id,
            pdf_url=pdf_url,
            full_text_loader=partial(extract_full_text, raw_paper),
        )


def extract_full_text(paper: ArxivPaperResult) -> str | None:
    for extract in (extract_text_from_html, extract_text_from_pdf, extract_text_from_tar):
        try:
            text = extract(paper)
        except Exception as exc:
            logger.warning("{} failed for {}: {}", extract.__name__, paper.title, exc)
            continue
        if text and text.strip():
            return text
    return None


def extract_text_from_html(paper: ArxivPaperResult) -> str | None:
    html_url = paper.entry_id.replace("/abs/", "/html/")
    try:
        return _extract_text_from_html_worker(html_url)
    except Exception as exc:
        logger.warning(f"HTML extraction failed for {paper.title}: {exc}")
        return None


def extract_text_from_pdf(paper: ArxivPaperResult) -> str | None:
    if paper.pdf_url is None:
        logger.warning(f"No PDF URL available for {paper.title}")
        return None
    return _run_with_hard_timeout(
        _extract_text_from_pdf_worker,
        (paper.pdf_url,),
        timeout=PDF_EXTRACT_TIMEOUT,
        operation="PDF extraction",
        paper_title=paper.title,
    )


def extract_text_from_tar(paper: ArxivPaperResult) -> str | None:
    source_url = paper.source_url()
    if source_url is None:
        logger.warning(f"No source URL available for {paper.title}")
        return None
    return _run_with_hard_timeout(
        _extract_text_from_tar_worker,
        (source_url, paper.entry_id),
        timeout=TAR_EXTRACT_TIMEOUT,
        operation="Tar extraction",
        paper_title=paper.title,
    )
