"""No chunk is longer than the embedding model reads (card 4019b568).

The stand-in tokenizer makes every non-space character one token and adds two special tokens: the
worst case for a text without spaces. With ``SCRUTATOR_TEST_BGE_TOKENIZER`` set to the pinned file
the same texts are also counted with the model's own tokenizer.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors

from scrutator.chunker import model_limit
from scrutator.chunker.engine import chunk_document
from scrutator.chunker.splitters import PAGE_ANCHOR_RE
from scrutator.config import settings
from scrutator.db.models import BookPackageIngestRequest, IndexResponse
from scrutator.metrics import metrics
from scrutator.search import book_ingest, embedder, indexer

CHINESE = "知识系统必须读完每一段文字。" * 200
TABLE = "| name | value |\n|---|---|\n" + "".join(f"|row{i}|{i * 7}|\n" for i in range(300))
LINK = "https://example.org/" + "a1b2c3d4" * 300
CODE = "def f():\n" + "".join(f"    x{i}={i}\n" for i in range(300))
RUSSIAN = "Поисковая система читает каждый абзац целиком и ничего не теряет. " * 120
TEXTS = [CHINESE, TABLE, LINK, CODE, RUSSIAN]


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Split(Regex("."), "isolated")]
    )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    monkeypatch.setattr(settings, "model_tokenizer_path", str(path))
    monkeypatch.setattr(settings, "model_tokenizer_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def _real_tokens(text: str) -> int:
    return sum(not char.isspace() for char in text) + 2


def test_the_limit_counts_the_two_special_tokens(stand_in):
    assert model_limit.split_to_model_limit("я" * 510) == ["я" * 510]
    pieces = model_limit.split_to_model_limit("я" * 511)
    assert [model_limit.model_tokens(piece) for piece in pieces] == [512, 3]


@pytest.mark.parametrize("text", TEXTS, ids=["chinese", "table", "link", "code", "russian"])
def test_pieces_are_within_the_limit_and_are_the_text(stand_in, text):
    pieces = model_limit.split_to_model_limit(text)
    assert len(pieces) > 1
    assert max(_real_tokens(piece) for piece in pieces) <= 512
    assert "".join(pieces).rstrip() == text.rstrip()


@pytest.mark.parametrize("kind", ["markdown", "python", "text"])
def test_every_strategy_is_bounded_also_with_a_large_estimate_budget(stand_in, kind):
    for text in TEXTS:
        chunks = chunk_document(f"# Head\n\n{text}", "a.md", source_type=kind, max_tokens=1024).chunks
        assert max(_real_tokens(chunk.content) for chunk in chunks) <= 512
        assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
        assert [chunk.metadata.model_tokens for chunk in chunks] == [_real_tokens(c.content) for c in chunks]
        assert {chunk.metadata.chunker for chunk in chunks} == {model_limit.chunker_id()}
        ids = {chunk.id for chunk in chunks}
        assert all(chunk.parent_id is None or chunk.parent_id in ids for chunk in chunks)


def test_a_chunk_that_fits_is_cut_as_before(stand_in, monkeypatch):
    text = "# One\n\nshort text\n\n## Two\n\n" + "word " * 60
    with_bound = chunk_document(text, "a.md").chunks
    monkeypatch.setattr(settings, "model_tokenizer_path", "")
    without = chunk_document(text, "a.md").chunks
    assert [(c.content, c.chunk_index, c.content_hash) for c in with_bound] == [
        (c.content, c.chunk_index, c.content_hash) for c in without
    ]
    assert "model_tokens" not in without[0].metadata.model_dump()


def test_a_page_anchor_is_never_cut_and_pieces_keep_their_page(stand_in):
    text = "# T\n\n" + "".join(f'<a id="p{page:04d}"></a>' + "字" * 481 for page in range(1, 9))
    chunks = chunk_document(text, "a.md").chunks
    assert len(PAGE_ANCHOR_RE.findall("".join(c.content for c in chunks if not c.content.endswith("...")))) == 8
    pages = [(c.metadata.page_start, c.metadata.page_end) for c in chunks[1:]]
    assert pages[-1][1] == 8 and all(start <= end for start, end in pages)
    for chunk in chunks[1:]:
        found = [int(m.group(1)) for m in PAGE_ANCHOR_RE.finditer(chunk.content)]
        assert not found or chunk.metadata.page_end == found[-1]


@pytest.mark.parametrize("fault", ["missing", "changed"])
def test_no_tokenizer_is_an_error_and_never_the_estimate(stand_in, monkeypatch, fault):
    if fault == "missing":
        monkeypatch.setattr(settings, "model_tokenizer_path", str(stand_in) + ".gone")
    else:
        monkeypatch.setattr(settings, "model_tokenizer_sha256", "0" * 64)
    with pytest.raises(model_limit.TokenizerUnavailable):
        chunk_document("some text", "a.md")


async def test_the_service_does_not_start_without_its_tokenizer(monkeypatch):
    from scrutator import health

    monkeypatch.setattr(settings, "model_tokenizer_path", "/nonexistent/tokenizer.json")
    with (
        patch.object(health, "get_pool", AsyncMock(side_effect=OSError)),
        pytest.raises(model_limit.TokenizerUnavailable),
    ):
        async with health.lifespan(health.app):
            pass


async def test_a_long_book_object_is_several_chunks_and_its_relations_hang_on_the_first(stand_in):
    request = BookPackageIngestRequest.model_validate(
        {
            "namespace": "books",
            "package_id": "p1",
            "manifest": {
                "book_id": "b",
                "title": "t",
                "language": "zh",
                "schema_version": "book-package/2",
                "content_sha256": "sha256:" + "0" * 64,
            },
            "objects": [
                {"object_id": "o1", "object_type": "claim", "content": CHINESE, "page": 3},
                {"object_id": "o2", "object_type": "claim", "content": "short"},
            ],
            "relations": [{"source_object_id": "o1", "target_object_id": "o2", "relation": "supports"}],
        }
    )
    stored: list[list[dict]] = []
    edges: list[dict] = []

    async def replace(chunks, embeddings, weights, *_):
        stored.append(chunks)
        assert len(chunks) == len(embeddings) == len(weights)
        return len(chunks)

    async def relate(**kwargs):
        edges.extend(kwargs["relations"])
        return len(edges)

    async def embed(texts):
        assert max(_real_tokens(text) for text in texts) <= 512
        return [[0.0]] * len(texts), [{}] * len(texts)

    with (
        patch.object(book_ingest, "replace_source_chunks_atomic", replace),
        patch.object(book_ingest, "upsert_book_relations", relate),
        patch.object(book_ingest, "upsert_namespace", AsyncMock(return_value=1)),
        patch.object(book_ingest, "_embed_single_document", embed),
    ):
        answer = await book_ingest.ingest_book_package(request)
    long_object = stored[0]
    assert len(long_object) > 1 and answer.objects_indexed == 2
    assert [c["chunk_index"] for c in long_object] == list(range(len(long_object)))
    assert "".join(c["content"] for c in long_object) == CHINESE
    assert {(c["metadata"]["object_id"], c["metadata"]["page_start"]) for c in long_object} == {("o1", 3)}
    assert edges[0]["source_chunk_id"] == long_object[0]["id"]


def _answer(flags: list) -> MagicMock:
    response = MagicMock(status_code=200)
    items = [{"index": i, "dense": [0.5] * 1024, "sparse_weights": {"7": 1.0}} for i in range(len(flags))]
    for item, flag in zip(items, flags, strict=True):
        if flag is not None:
            item["truncated"] = flag
    response.json.return_value = {"data": items}
    return response


@pytest.mark.parametrize(
    ("flags", "expected"), [([False, False], 0), ([True, False], 1), ([None, None], None), ([True, None], 1)]
)
async def test_what_the_service_cut_is_counted_and_silence_is_not_zero(flags, expected):
    client = AsyncMock()
    client.post.return_value = _answer(flags)
    before = (metrics._embed_inputs_cut, metrics._embed_inputs_cut_unknown)
    with patch.object(embedder, "get_client", return_value=client), embedder.tally_cuts() as tally:
        await embedder.embed_dense_sparse(["a", "b"])
    assert tally.chunks_cut == expected
    assert metrics._embed_inputs_cut - before[0] == flags.count(True)
    assert metrics._embed_inputs_cut_unknown - before[1] == flags.count(None)
    assert "scrutator_embedding_inputs_cut_total " in metrics.render()


@pytest.mark.parametrize(
    ("value", "always", "shown"),
    [(0, False, False), (None, False, False), (2, False, True), (None, True, True), (0, True, True)],
)
def test_the_receipt_names_a_cut(monkeypatch, value, always, shown):
    monkeypatch.setattr(settings, "ingest_receipt_include_cut", always)
    data = IndexResponse(
        chunks_indexed=1, source_path="a", namespace="n", strategy_used="s", chunks_cut=value
    ).model_dump()
    assert ("chunks_cut" in data) is shown
    assert data.get("chunks_cut") == (value if shown else None)


async def test_an_index_call_carries_the_count_into_its_receipt(monkeypatch):
    client = AsyncMock()
    client.post.return_value = _answer([True])
    monkeypatch.setattr(settings, "embedding_dense_sparse_enabled", True)

    with (
        patch.object(embedder, "get_client", return_value=client),
        patch.object(indexer, "replace_source_chunks_atomic", AsyncMock(return_value=1)),
        patch.object(indexer, "upsert_namespace", AsyncMock(return_value=1)),
    ):
        answer = await indexer.index_document("a short text", "a.md")
    assert answer.chunks_cut == 1


class _Connection:
    def __init__(self, rows):
        self.rows = rows
        self.asked: dict = {}

    @asynccontextmanager
    async def transaction(self, **options):
        self.asked = options
        yield

    async def cursor(self, sql, prefetch):
        for row in self.rows:
            yield row


async def test_the_count_program_prints_numbers_and_only_reads(stand_in, capsys, tmp_path):
    from scrutator.tools.count_over_limit import count

    def row(path, content, marked=False):
        return {"namespace": "n", "source_path": path, "source_type": "markdown", "content": content, "marked": marked}

    connection = _Connection([row("a", "я" * 510, True), row("b", "я" * 511), row("b", "я" * 600), row("c", "x")])
    sources = (tmp_path / "s.txt").open("w")
    result = await count(connection, 512, sources)
    sources.close()
    assert result == {
        "n": {"chunks": 4, "marked": 1, "over": 2, "over:markdown": 2, "tokens_unread": 91, "sources_affected": 1}
    }
    assert connection.asked["readonly"] is True
    assert (tmp_path / "s.txt").read_text() == "n\tb\tmarkdown\n"
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(not os.environ.get("SCRUTATOR_TEST_BGE_TOKENIZER"), reason="NOT_MEASURED: no model tokenizer file")
def test_with_the_tokenizer_of_the_model(monkeypatch):
    path = os.environ["SCRUTATOR_TEST_BGE_TOKENIZER"]
    monkeypatch.setattr(settings, "model_tokenizer_path", path)
    exotic = "ﷺ ㍿ … ½ ﬁ 👩‍👩‍👧‍👦 " * 300
    for text in [*TEXTS, exotic]:
        chunks = chunk_document(text, "a.md", max_tokens=1024).chunks
        assert max(model_limit.model_tokens(c.content) for c in chunks) <= 512
        whole = model_limit.split_to_model_limit(text)
        assert "".join(whole).rstrip() == text.rstrip()
