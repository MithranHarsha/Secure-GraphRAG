from graphrag.security import (
    BaseDetector,
    PIIDetector,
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

def test_base_detector_cannot_be_used_directly():
    try:
        BaseDetector()
        assert False, "BaseDetector should not be instantiated directly"
    except TypeError:
        assert True


def test_pii_detector_email():
    detector = PIIDetector()

    findings = detector.scan(
        "Contact Alice at alice@example.com for more information."
    )

    assert len(findings) == 1
    assert findings[0].label == "EMAIL"
    assert findings[0].value == "alice@example.com"
    assert findings[0].finding_type == FindingType.PII


def test_pii_detector_phone():
    detector = PIIDetector()

    findings = detector.scan(
        "Call me at +91 98765 43210."
    )

    phone_findings = [
        finding
        for finding in findings
        if finding.label == "PHONE"
    ]

    assert len(phone_findings) == 1
    assert phone_findings[0].finding_type == FindingType.PII


def test_pii_detector_credit_card():
    detector = PIIDetector()

    findings = detector.scan(
        "Card number: 4111 1111 1111 1111"
    )

    card_findings = [
        finding
        for finding in findings
        if finding.label == "CREDIT_CARD"
    ]

    assert len(card_findings) == 1
    assert card_findings[0].severity == Severity.HIGH


def test_pii_detector_ip_address():
    detector = PIIDetector()

    findings = detector.scan(
        "The server is running at 192.168.1.10."
    )

    ip_findings = [
        finding
        for finding in findings
        if finding.label == "IP_ADDRESS"
    ]

    assert len(ip_findings) == 1
    assert ip_findings[0].value == "192.168.1.10"


def test_pii_detector_multiple_findings():
    detector = PIIDetector()

    text = """
    Contact alice@example.com.
    Phone: +91 98765 43210.
    Server: 192.168.1.10.
    """

    findings = detector.scan(text)

    labels = {finding.label for finding in findings}

    assert "EMAIL" in labels
    assert "PHONE" in labels
    assert "IP_ADDRESS" in labels


def test_pii_detector_empty_text():
    detector = PIIDetector()

    findings = detector.scan("")

    assert findings == []


def test_pii_detector_invalid_input():
    detector = PIIDetector()

    try:
        detector.scan(None)
        assert False, "Expected TypeError"
    except TypeError:
        assert True

def test_pii_detector_ignores_normal_text():
    detector = PIIDetector()

    findings = detector.scan(
        "The project was completed successfully in 2026."
    )

    assert findings == []


def test_pii_detector_ignores_invalid_email():
    detector = PIIDetector()

    findings = detector.scan(
        "Contact alice@example or alice@ for more information."
    )

    email_findings = [
        finding
        for finding in findings
        if finding.label == "EMAIL"
    ]

    assert email_findings == []


def test_pii_detector_ignores_short_numbers():
    detector = PIIDetector()

    findings = detector.scan(
        "The student scored 12345 marks."
    )

    phone_findings = [
        finding
        for finding in findings
        if finding.label == "PHONE"
    ]

    assert phone_findings == []


def test_pii_detector_ignores_invalid_ip():
    detector = PIIDetector()

    findings = detector.scan(
        "The server address is 999.999.999.999."
    )

    ip_findings = [
        finding
        for finding in findings
        if finding.label == "IP_ADDRESS"
    ]

    assert ip_findings == []


def test_pii_detector_finding_position():
    detector = PIIDetector()

    text = "Hello\nContact alice@example.com"

    findings = detector.scan(text)

    email_findings = [
        finding
        for finding in findings
        if finding.label == "EMAIL"
    ]

    assert len(email_findings) == 1
    assert email_findings[0].line == 2
    assert email_findings[0].column == 9


def test_pii_detector_confidence_is_present():
    detector = PIIDetector()

    findings = detector.scan(
        "Contact alice@example.com"
    )

    assert len(findings) == 1
    assert "confidence" in findings[0].metadata
    assert 0.0 <= findings[0].metadata["confidence"] <= 1.0