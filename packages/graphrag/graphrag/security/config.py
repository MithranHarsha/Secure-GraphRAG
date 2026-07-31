"""
Configuration for the SecurityGraphRAG framework.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class SecurityConfig:
    """
    Global configuration for all security modules.
    """

    # Enable/Disable modules
    enable_pii_detection: bool = True
    enable_secret_detection: bool = True
    enable_prompt_injection_detection: bool = True
    enable_entity_filtering: bool = True

    # Limits
    max_document_size_mb: int = 50
    max_findings_per_document: int = 1000

    # Prompt injection score threshold
    prompt_injection_threshold: float = 0.65

    # Blocked entity labels
    blocked_entity_labels: List[str] = field(
        default_factory=lambda: [
            "PASSWORD",
            "SECRET",
            "TOKEN",
            "API_KEY",
            "JWT",
            "PRIVATE_KEY",
            "SESSION_ID",
            "ACCESS_KEY",
        ]
    )

    # Logging
    log_level: str = "INFO"

    # Reporting
    generate_security_report: bool = True