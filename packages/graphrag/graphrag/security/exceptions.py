"""
Custom exceptions used throughout SecurityGraphRAG.
"""


class SecurityPipelineError(Exception):
    """Base class for all security pipeline errors."""

    pass


class DetectorError(SecurityPipelineError):
    """Raised when a detector fails."""

    pass


class ConfigurationError(SecurityPipelineError):
    """Raised when security configuration is invalid."""

    pass


class DocumentTooLargeError(SecurityPipelineError):
    """Raised when the document exceeds the configured size."""

    pass


class UnsupportedDocumentError(SecurityPipelineError):
    """Raised when the document type is unsupported."""

    pass