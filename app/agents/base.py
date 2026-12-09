"""Base class for single-responsibility agents in FindIt Detective."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class BaseAgent(ABC, Generic[InputT, OutputT]):
    """Abstract base agent enforcing typed input/output contracts and structured logging."""

    name: str = "BaseAgent"

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"app.agents.{self.name}")

    @abstractmethod
    async def run(self, data: InputT) -> OutputT:
        """Execute this agent's single responsibility on typed input."""
