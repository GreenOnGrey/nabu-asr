"""nabu-asr: the speech recognition service of the Nabu stand (FTR.NAB.MEM-0003 tech §2)."""

from __future__ import annotations

from .main import create_app

# The ASGI application of uvicorn; the engine is loaded in its lifespan, not at import.
app = create_app()

__all__ = ["app", "create_app"]
