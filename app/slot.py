"""The engine of one process: loaded once, in the background, and reported by /healthz.

`/healthz` answers 200 only when the weights are loaded — the startup probe of the chart waits for
the downloaded model (FTR.NAB.MEM-0003 tech §2). A failed load leaves the service answering instead
of crash-looping, and a later request tries again after a pause: the weights may arrive on the
volume later.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

from starlette.concurrency import run_in_threadpool

from config import Settings
from engines import LANGUAGES, build_engine
from engines.base import Engine

log = logging.getLogger("nabu_asr")

# A broken deployment answers probes, not a download attempt per request.
RETRY_AFTER = 30.0


class EngineSlot:
    def __init__(self, settings: Settings, engine: Engine | None = None) -> None:
        self._settings = settings
        self._engine = engine
        self._lock = asyncio.Lock()
        self._loader: asyncio.Task[None] | None = None
        self._retry_at = 0.0

    @property
    def ready(self) -> bool:
        return self._engine is not None

    @property
    def name(self) -> str:
        return self._engine.name if self._engine is not None else self._settings.engine

    @property
    def model(self) -> str:
        return self._engine.model if self._engine is not None else self._settings.model

    @property
    def languages(self) -> frozenset[str]:
        """The languages of the loaded engine, or of the one this deployment is configured with."""
        if self._engine is not None:
            return self._engine.languages
        return LANGUAGES[self._settings.engine]

    def start(self) -> None:
        """Load the engine in the background: the server answers probes while the weights arrive."""
        if self._engine is None:
            self._loader = asyncio.create_task(self.load(), name="load-engine")

    async def load(self) -> Engine | None:
        async with self._lock:
            if self._engine is not None:
                return self._engine
            if time.monotonic() < self._retry_at:
                return None
            try:
                engine = await run_in_threadpool(build_engine, self._settings)
            except Exception as exc:
                # No audio and no text can reach this line; the failure is the model or its weights.
                self._retry_at = time.monotonic() + RETRY_AFTER
                log.warning(
                    "engine %s model %s is not loaded: %s: %s",
                    self._settings.engine,
                    self._settings.model,
                    type(exc).__name__,
                    str(exc)[:400],
                )
                return None
            self._engine = engine
            log.info(
                "engine %s model %s is loaded from %s",
                self._settings.engine,
                self._settings.model,
                self._settings.model_path,
            )
            return engine

    async def get(self) -> Engine | None:
        """The engine now, or after one load attempt; None when the load failed."""
        if self._engine is not None:
            return self._engine
        return await self.load()

    async def stop(self) -> None:
        if self._loader is not None and not self._loader.done():
            self._loader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loader
        engine, self._engine = self._engine, None
        if engine is not None:
            await run_in_threadpool(engine.close)
