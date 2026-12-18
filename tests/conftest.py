"""A real Postgres (PGlite) fixture for standalone Infera / lab tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from trackinizer.lib.postgres import PGliteEngine
from trackinizer.server.store.core import Store


@pytest.fixture(scope="session")
def pglite_extensions() -> tuple[str, ...]:
    return ("pgvector",)


@pytest_asyncio.fixture(loop_scope="session")
async def pglite_db(pglite_engine: PGliteEngine) -> AsyncIterator[PGliteEngine]:
    async with pglite_engine.acquire() as conn:
        await conn.execute("DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public;")
    await Store(pglite_engine).bootstrap()
    yield pglite_engine


@pytest.fixture
def store(pglite_db: PGliteEngine) -> Store:
    return Store(pglite_db)
