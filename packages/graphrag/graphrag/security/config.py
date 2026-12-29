"""Configuration for the SecurityGraphRAG framework."""

from pydantic import BaseModel, Field


class SecurityConfig(BaseModel):
    """Configuration section for security screening.

    Used directly by the security modules and as the ``security`` section
    of settings.yaml.
    """

    enable_pii_detection: bool = Field(
        description="Whether to scan for personally identifiable information.",
        default=True,
    )
    enable_secret_detection: bool = Field(
        description="Whether to scan for API keys, tokens, passwords, and private keys.",
        default=True,
    )
    enable_prompt_injection_detection: bool = Field(
        description="Whether to scan for prompt injection attempts.",
        default=True,
    )
    enable_entity_filtering: bool = Field(
        description="Whether to drop sensitive entities and relationships from the graph.",
        default=True,
    )
    max_document_size_mb: int = Field(
        description="Documents larger than this are skipped during indexing.",
        default=50,
        gt=0,
    )
    max_findings_per_document: int = Field(
        description="The maximum number of findings listed in a security report. Redaction always covers every finding.",
        default=1000,
        gt=0,
    )
    prompt_injection_threshold: float = Field(
        description="The minimum confidence for a prompt injection match to count.",
        default=0.65,
        ge=0,
        le=1,
    )
    blocked_entity_labels: list[str] = Field(
        description="Entity types that are never stored in the graph.",
        default=[
            "PASSWORD",
            "SECRET",
            "TOKEN",
            "API_KEY",
            "JWT",
            "PRIVATE_KEY",
            "SESSION_ID",
            "ACCESS_KEY",
        ],
    )
