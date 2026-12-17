"""Custom exceptions used throughout SecurityGraphRAG."""


class SecurityPipelineError(Exception):
    """Base class for all security pipeline errors."""


class DetectorError(SecurityPipelineError):
    """Raised when a detector fails."""


class ConfigurationError(SecurityPipelineError):
    """Raised when security configuration is invalid."""


class DocumentTooLargeError(SecurityPipelineError):
    """Raised when the document exceeds the configured size."""


class UnsupportedDocumentError(SecurityPipelineError):
    """Raised when the document type is unsupported."""
