"""HTTP-independent errors raised by the Nirmal domain and persistence layers."""

from __future__ import annotations

from typing import Any


class NirmalError(Exception):
    code = "nirmal_error"
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        retryable: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code if code is not None else type(self).code
        self.retryable = retryable if retryable is not None else type(self).retryable
        self.details = dict(details or {})


class ValidationFailure(NirmalError):
    code = "validation_error"


class NotFoundError(NirmalError):
    code = "not_found"


class ConflictError(NirmalError):
    code = "conflict"


class RevisionConflictError(ConflictError):
    code = "revision_conflict"

    def __init__(self, message: str, *, current_revision: int, **kwargs: Any) -> None:
        details = dict(kwargs.pop("details", {}) or {})
        details["current_revision"] = current_revision
        super().__init__(message, details=details, **kwargs)
        self.current_revision = current_revision


class PrerequisiteUnavailableError(NirmalError):
    code = "prerequisite_unavailable"


class CapacityError(NirmalError):
    code = "capacity"
    retryable = True
