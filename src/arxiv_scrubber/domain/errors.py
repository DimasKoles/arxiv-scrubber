"""Plain-language errors raised by domain validation rules."""

from __future__ import annotations

from arxiv_scrubber.domain.messages import Message


class DomainError(Exception):
    """An error whose message is safe to show to the Researcher."""

    def __init__(self, message: Message) -> None:
        super().__init__(message.code)
        self.message = message


class InvalidArxivId(DomainError):
    """Raised when text is not a supported arXiv identifier."""

    def __init__(self, text: str) -> None:
        super().__init__(Message("import.identifiers_invalid", {"identifiers": text}))
        self.text = text


class PeriodTooLong(DomainError):
    """Raised when an on-demand search spans more than twelve months."""


class InvalidPeriod(DomainError):
    """Raised when a search period ends before it starts."""


class SearchInvalid(DomainError):
    """Raised when a search cannot start because a required model role is unavailable."""


class ProfileInvalid(DomainError):
    """Raised when an interest profile cannot be saved."""


class ClaimInvalid(DomainError):
    """Raised when a research claim cannot be saved."""


class DraftInvalid(DomainError):
    """Raised when an uploaded draft or a draft action is rejected."""


class ImportInvalid(DomainError):
    """Raised when an own-paper import request cannot be started."""


class ReviewInvalid(DomainError):
    """Raised when an initial review cannot be started or advanced."""


class JournalInvalid(DomainError):
    """Raised when a journal filter is not a usable period."""


class ConnectionInvalid(DomainError):
    """Raised when an AI connection cannot be created or deleted."""
