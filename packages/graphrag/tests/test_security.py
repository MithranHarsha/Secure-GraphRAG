from graphrag.security import (
    SecurityConfig,
    SecurityFinding,
    SecurityReport,
    Severity,
    FindingType,
    get_security_logger,
)


def test_security_framework():

    config = SecurityConfig()

    logger = get_security_logger()

    logger.info("SecurityGraphRAG initialized successfully")

    finding = SecurityFinding(
        finding_type=FindingType.PII,
        severity=Severity.HIGH,
        label="EMAIL",
        value="test@example.com",
        line=10,
        reason="Email detected",
    )

    report = SecurityReport(document_name="sample.txt")
    report.add(finding)

    assert report.total_findings == 1
    assert report.findings[0].label == "EMAIL"
    assert config.enable_pii_detection