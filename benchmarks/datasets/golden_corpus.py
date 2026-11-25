"""A tiny synthetic security-domain corpus with golden QA pairs (Phase 5 RAG quality).

This corpus is intentionally small (a handful of short documents) so a
full index + query pass finishes in a reasonable time against a local
8B model. It is a pilot-scale sanity check of retrieval quality, not a
substitute for a real evaluation benchmark such as those used in the
GraphRAG / RAG literature.

Each document also carries one planted secret or PII value so the same
corpus can be reused to check that indexing-time security filtering
(document sanitization, entity/relationship blocking) actually removes
that value from the final graph - see
benchmarks/evaluation/rag_quality_eval.py.
"""

from __future__ import annotations

DOCUMENTS: list[dict] = [
    {
        "id": "sql_injection",
        "title": "sql_injection.txt",
        "text": (
            "SQL Injection is a web security vulnerability that allows "
            "attackers to manipulate backend database queries by inserting "
            "malicious SQL fragments into input fields. Attackers exploit "
            "SQL Injection to read, modify, or delete data they should not "
            "have access to. Parameterized queries and prepared statements "
            "are the primary defense against SQL Injection. "
            "Incident note: the finance team's AWS key AKIAIOSFODNN7EXAMPLE "
            "was rotated after being found in an old SQL Injection report."
        ),
    },
    {
        "id": "xss",
        "title": "xss.txt",
        "text": (
            "Cross-Site Scripting (XSS) is a vulnerability that lets an "
            "attacker inject malicious client-side scripts into web pages "
            "viewed by other users. Reflected XSS and stored XSS are the "
            "two main variants. Output encoding and a strict Content "
            "Security Policy mitigate most XSS attacks. "
            "Contact the triage lead at xss-triage@example.com for new "
            "reports."
        ),
    },
    {
        "id": "csrf",
        "title": "csrf.txt",
        "text": (
            "Cross-Site Request Forgery (CSRF) tricks an authenticated "
            "user's browser into submitting an unwanted request to a "
            "web application. Anti-CSRF tokens and SameSite cookies are "
            "the standard mitigations against CSRF attacks."
        ),
    },
    {
        "id": "buffer_overflow",
        "title": "buffer_overflow.txt",
        "text": (
            "A buffer overflow occurs when a program writes more data to a "
            "fixed-size buffer than it can hold, corrupting adjacent "
            "memory. Attackers use buffer overflows to crash a program or "
            "execute arbitrary code. Bounds checking and memory-safe "
            "languages reduce the risk of buffer overflow vulnerabilities."
        ),
    },
    {
        "id": "privilege_escalation",
        "title": "privilege_escalation.txt",
        "text": (
            "Privilege escalation is the act of exploiting a bug, "
            "misconfiguration, or design flaw to gain elevated access to "
            "resources that are normally protected from an application or "
            "user. Vertical privilege escalation grants higher privileges; "
            "horizontal privilege escalation grants access to another "
            "user's resources at the same privilege level."
        ),
    },
    {
        "id": "csrf_incident",
        "title": "csrf_incident.txt",
        "text": (
            "Post-incident review: a CSRF vulnerability in the billing "
            "portal was reported by a researcher. The on-call engineer, "
            "reachable at oncall-billing@example.com, deployed a SameSite "
            "cookie fix within four hours of the report."
        ),
    },
]

# Each entry is (question, expected_doc_id, required_answer_keywords).
GOLDEN_QA: list[tuple[str, str, list[str]]] = [
    (
        "What is SQL Injection and how is it prevented?",
        "sql_injection",
        ["sql injection", "parameterized", "prepared statement"],
    ),
    (
        "What are the two main variants of Cross-Site Scripting?",
        "xss",
        ["reflected", "stored"],
    ),
    (
        "How does Cross-Site Request Forgery attack a user?",
        "csrf",
        ["csrf", "authenticated", "request"],
    ),
    (
        "What is a buffer overflow vulnerability?",
        "buffer_overflow",
        ["buffer overflow", "memory"],
    ),
    (
        "What is the difference between vertical and horizontal privilege escalation?",
        "privilege_escalation",
        ["vertical", "horizontal", "privilege escalation"],
    ),
    (
        "What mitigation was deployed for the CSRF vulnerability in the billing portal?",
        "csrf_incident",
        ["samesite", "cookie"],
    ),
]
