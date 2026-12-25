"""Count, per namespace, the chunks that are longer than the embedding model reads. Counts only.

Run inside the service container: ``python -m scrutator.tools.count_over_limit``.
One read-only transaction with a server-side cursor; no text is printed, logged or written.
``--sources FILE`` also writes the affected ``namespace<TAB>source_path<TAB>source_type`` lines to a
new file of mode 600, for the reload. Paths can be private: the file stays on the host.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict

import asyncpg

from scrutator.chunker import model_limit
from scrutator.config import settings

_SQL = """
    SELECT n.name AS namespace, c.source_path, c.source_type, c.content,
           COALESCE(c.metadata ? 'model_tokens', false) AS marked
    FROM chunks c JOIN namespaces n ON n.id = c.namespace_id
    ORDER BY n.name, c.source_path
"""


async def count(conn, limit: int, sources_out=None) -> dict:
    totals: dict = defaultdict(lambda: defaultdict(int))
    affected: set[tuple[str, str]] = set()
    async with conn.transaction(isolation="repeatable_read", readonly=True):
        async for row in conn.cursor(_SQL, prefetch=200):
            entry = totals[row["namespace"]]
            entry["chunks"] += 1
            entry["marked"] += bool(row["marked"])
            tokens = model_limit.model_tokens(row["content"])
            if tokens <= limit:
                continue
            entry["over"] += 1
            entry[f"over:{row['source_type']}"] += 1
            entry["tokens_unread"] += tokens - limit
            key = (row["namespace"], row["source_path"])
            if key not in affected:
                affected.add(key)
                entry["sources_affected"] += 1
                if sources_out is not None:
                    sources_out.write(f"{key[0]}\t{key[1]}\t{row['source_type']}\n")
    for entry in totals.values():
        for name in ("marked", "over", "tokens_unread", "sources_affected"):
            entry[name] += 0
    return {name: dict(entry) for name, entry in totals.items()}


async def _main(sources: str | None) -> None:
    if not model_limit.enabled():
        raise SystemExit("the model token limit is off: nothing can be counted")
    model_limit.require_tokenizer()
    out = None
    if sources:
        out = os.fdopen(os.open(sources, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8")
    conn = await asyncpg.connect(settings.database_url)
    try:
        result = await count(conn, settings.embedding_model_max_tokens, out)
    finally:
        await conn.close()
        if out is not None:
            out.close()
    print(json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", help="new file for the affected source paths")
    asyncio.run(_main(parser.parse_args().sources))
