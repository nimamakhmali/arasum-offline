"""Structured errors. Every error has a stable machine-readable `code`."""
from __future__ import annotations


def error_payload(code, message, details=None):
    body = {"code": code, "message": message}
    if details:
        body["details"] = details
    return {"error": body}


class SummarizerError(Exception):
    code = "INTERNAL_ERROR"
    http_status = 500

    def __init__(self, message, **details):
        super().__init__(message)
        self.message = message
        self.details = details

    def to_payload(self):
        return error_payload(self.code, self.message, self.details or None)


class EmptyText(SummarizerError):
    code, http_status = "EMPTY_TEXT", 422


class InvalidRatio(SummarizerError):
    code, http_status = "INVALID_RATIO", 422


class InvalidFormat(SummarizerError):
    code, http_status = "INVALID_FORMAT", 422


class NotArabic(SummarizerError):
    code, http_status = "NOT_ARABIC", 422


class TextTooShort(SummarizerError):
    code, http_status = "TEXT_TOO_SHORT", 422


class TextTooLong(SummarizerError):
    code, http_status = "TEXT_TOO_LONG", 422


class Unauthorized(SummarizerError):
    code, http_status = "UNAUTHORIZED", 401


class ModelUnavailable(SummarizerError):
    code, http_status = "MODEL_UNAVAILABLE", 503


class ServerBusy(SummarizerError):
    code, http_status = "SERVER_BUSY", 503


class GenerationFailed(SummarizerError):
    code, http_status = "GENERATION_FAILED", 500
