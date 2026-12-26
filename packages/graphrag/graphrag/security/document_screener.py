"""Screens document rows before they are written to the documents table."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from .exceptions import DocumentTooLargeError
from .pipeline import SecurityPipeline, merged_spans, sanitize_text
from .risk_engine import RiskAction
from .secret_detector import SecretDetector

if TYPE_CHECKING:
    from .config import SecurityConfig

logger = logging.getLogger(__name__)

# A document is dropped when redaction would remove more than this fraction of
# it. Otherwise only the flagged spans are redacted and the rest is kept, so one
# embedded secret does not cost the whole document.
MAX_REDACTED_FRACTION_BEFORE_DROP = 0.6


class DocumentScreener:
    """
    Redact or drop document rows, keeping count of both.

    Every way of loading documents (full index, incremental update, and
    caller-supplied dataframes) must go through this class.
    """

    def __init__(self, pipeline: SecurityPipeline | None = None):
        self.pipeline = pipeline or SecurityPipeline()
        self._title_detector = (
            SecretDetector() if self.pipeline.config.enable_secret_detection else None
        )
        self.blocked_count = 0
        self.sanitized_count = 0

    @classmethod
    def from_config(cls, config: SecurityConfig) -> DocumentScreener:
        """Create a screener that uses the given security settings."""
        return cls(SecurityPipeline(config))

    def screen(self, row: dict[str, Any]) -> dict[str, Any] | None:
        """Return the row with risky text redacted, or None to drop it."""
        row = dict(row)

        title = row.get("title")
        if isinstance(title, str) and self._title_detector is not None:
            title = sanitize_text(title, self._title_detector.scan(title))
            row["title"] = title

        text = row.get("text")
        changed = False
        if isinstance(text, str):
            # Null bytes carry no meaning in text but can split a secret in two.
            text = text.replace("\x00", "")
            try:
                result = self.pipeline.scan(text, document_name=str(title))
            except DocumentTooLargeError as e:
                self.blocked_count += 1
                logger.warning("Document '%s' skipped: %s", title, e)
                return None

            if result.action in (RiskAction.BLOCK, RiskAction.SANITIZE):
                # Measured on the original text, because the placeholder's own
                # length would distort the ratio for short documents.
                flagged = sum(
                    end - start for start, end in merged_spans(result.findings)
                )
                if flagged / len(text) > MAX_REDACTED_FRACTION_BEFORE_DROP:
                    self.blocked_count += 1
                    logger.warning(
                        "Document '%s' blocked by security pipeline "
                        "(risk=%s, findings=%d, redaction would strip "
                        "%.0f%% of the document)",
                        title,
                        result.risk_level,
                        len(result.findings),
                        flagged / len(text) * 100,
                    )
                    return None
                text = sanitize_text(text, result.findings)
                changed = True
                logger.info(
                    "Document '%s' redacted by security pipeline "
                    "(risk=%s, %d finding(s) redacted, document kept)",
                    title,
                    result.risk_level,
                    len(result.findings),
                )
            row["text"] = text
            # Redaction removes the evidence, so keep a note for trust scoring.
            row["security_findings"] = ",".join(
                sorted({finding.finding_type.value for finding in result.findings})
            )

        raw_data = row.get("raw_data")
        clean_raw_data = self._sanitize_value(raw_data)
        # Structured inputs keep the source row, which repeats the text.
        if isinstance(raw_data, dict | list) and clean_raw_data != raw_data:
            row["raw_data"] = clean_raw_data
            changed = True

        if changed:
            self.sanitized_count += 1
        return row

    def report(self, callbacks: Any = None) -> None:
        """Log the totals and send them to callbacks that support it."""
        if self.blocked_count or self.sanitized_count:
            logger.info(
                "Security pipeline: %d document(s) blocked, %d sanitized",
                self.blocked_count,
                self.sanitized_count,
            )
        if callbacks and hasattr(callbacks, "log_security_event"):
            callbacks.log_security_event("documents_blocked", self.blocked_count)
            callbacks.log_security_event("documents_sanitized", self.sanitized_count)

    def _sanitize_value(self, value: Any) -> Any:
        """Redact strings nested anywhere inside a raw source row."""
        if isinstance(value, dict):
            return {key: self._sanitize_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._sanitize_value(item) for item in value]
        if not isinstance(value, str):
            return value

        value = value.replace("\x00", "")
        try:
            result = self.pipeline.scan(value)
        except DocumentTooLargeError:
            return "[REDACTED]"
        if result.action in (RiskAction.BLOCK, RiskAction.SANITIZE):
            return sanitize_text(value, result.findings)
        return value
