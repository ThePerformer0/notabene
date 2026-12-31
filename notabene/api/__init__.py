"""HTTP API of NotaBene, built with FastAPI on the same services as the CLI."""

from notabene.api.app import create_app
from notabene.api.settings import Settings

__all__ = ["create_app", "Settings"]
