"""Errors of the service: one shape `{ code, message }` for the client (tech §2).

The message names a code of the contract or the deployment, never the audio and never the text.
"""

from __future__ import annotations


class AsrError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
