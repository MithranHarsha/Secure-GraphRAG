"""Configuration for the SecurityGraphRAG framework."""

from pydantic import BaseModel, Field


class TrustConfig(BaseModel):
    """Configuration for trust scoring in local search.

    A signal's weight says how strongly it moves the score. 0 turns it off.
    """

    enabled: bool = Field(
        description="Whether local search ignores text with a low trust score.",
        default=False,
    )
    threshold: float = Field(
        description="Text units that score below this are ignored. 0.5 is neutral.",
        default=0.4,
        ge=0,
        le=1,
    )
    source_field: str | None = Field(
        description="The input column that names a document's source. By default, each file is its own source.",
        default=None,
    )
    source_reliability: dict[str, float] = Field(
        description="How reliable each known source is, from 0 to 1.",
        default={},
    )
    default_source_reliability: float = Field(
        description="The reliability of sources that are not listed. 0.5 is neutral.",
        default=0.5,
        ge=0,
        le=1,
    )
    duplicate_similarity: float = Field(
        description="Text units that share this fraction of their words count as one source.",
        default=0.6,
        ge=0,
        le=1,
    )
    check_contradictions: bool = Field(
        description="Whether a model compares unlisted text with reliable sources. Costs up to 3 short calls per text unit on the first query, and the replies are cached.",
        default=False,
    )
    contradiction_model_id: str = Field(
        description="The completion model that compares the text.",
        default="default_completion_model",
    )
    source_weight: float = Field(
        description="The weight of source reliability.", default=1.0, ge=0
    )
    risk_weight: float = Field(
        description="The weight of prompt injection findings.", default=1.0, ge=0
    )
    corroboration_weight: float = Field(
        description="The weight of agreement between independent sources.",
        default=1.0,
        ge=0,
    )
    consistency_weight: float = Field(
        description="The weight of contradictions with better supported text.",
        default=1.0,
        ge=0,
    )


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
    trust: TrustConfig = Field(
        description="Trust scoring for local search.",
        default=TrustConfig(),
    )
