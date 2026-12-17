"""Draw the README and report charts from the saved benchmark results.

Every number comes from a JSON file in benchmarks/results/. Each chart is
written twice, for GitHub's light and dark themes.

Usage: python -m benchmarks.evaluation.plot_charts
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
CHARTS = RESULTS / "charts"
WIDTH = 820
BAR = 14
ARMS = {"graphrag": "GraphRAG v3.1.1", "security": "SecurityGraphRAG"}


@dataclass(frozen=True)
class Theme:
    """Colors for one GitHub theme."""

    surface: str
    ink: str
    muted: str
    grid: str
    graphrag: str
    security: str
    neutral: str


THEMES = {
    "light": Theme(
        "#ffffff", "#191919", "#666666", "#e7e7e7", "#f47230", "#257de0", "#8c8c8c"
    ),
    "dark": Theme(
        "#191919", "#efefef", "#9c9c9c", "#303030", "#e76624", "#338ced", "#8c8c8c"
    ),
}


@dataclass
class Canvas:
    """Collects SVG elements and wraps them in a document."""

    theme: Theme
    title: str
    parts: list[str] = field(default_factory=list)

    def text(self, x, y, text, size=13, color=None, anchor="start", weight=400):
        """Add a line of text."""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color or self.theme.ink}">{escape(text)}</text>'
        )

    def line(self, x1, y1, x2, y2, color=None, width=1):
        """Add a straight line."""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color or self.theme.grid}" stroke-width="{width}"/>'
        )

    def dot(self, x, y, color):
        """Add a marker with a ring in the surface color."""
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" '
            f'stroke="{self.theme.surface}" stroke-width="2"/>'
        )

    def bar(self, x, y, width, color):
        """Add a horizontal bar, square at the baseline and rounded at the end."""
        if width > 0:
            self.parts.append(
                f'<path d="M{x:.1f} {y:.1f}h{width - 4:.1f}a4 4 0 0 1 4 4v{BAR - 8}'
                f'a4 4 0 0 1 -4 4h{4 - width:.1f}z" fill="{color}"/>'
            )

    def heading(self, text):
        """Add the chart title."""
        self.text(24, 34, text, 18, weight=600)

    def legend(self, items, y=50):
        """Add a row of color keys."""
        x = 24
        for name, color in items:
            self.parts.append(
                f'<rect x="{x}" y="{y}" width="12" height="12" rx="3" fill="{color}"/>'
            )
            self.text(x + 18, y + 10.5, name, 13, self.theme.muted)
            x += 40 + 7.2 * len(name)

    def render(self, height) -> str:
        """Return the SVG document."""
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
            f'height="{height:.0f}" viewBox="0 0 {WIDTH} {height:.0f}" role="img" '
            'font-family="system-ui, -apple-system, Helvetica, Arial, sans-serif">\n'
            f"<title>{escape(self.title)}</title>\n"
            f'<rect width="{WIDTH}" height="{height:.0f}" rx="8" '
            f'fill="{self.theme.surface}"/>\n' + "\n".join(self.parts) + "\n</svg>\n"
        )


def _load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def _percent_grid(c: Canvas, left, right, top, bottom):
    for i in range(5):
        x = left + i / 4 * (right - left)
        c.line(x, top, x, bottom)
        c.text(x, bottom + 16, f"{i * 25}%", 11, c.theme.muted, "middle")


def highlights(theme: Theme) -> str:
    """Draw the four headline numbers."""
    compare = _load("baseline_comparison_eval")
    detect = _load("detector_eval")
    overhead = _load("performance_eval")["real_indexing_run"]
    runs = compare["runs_per_arm"]
    leaks = {
        a: compare["summary"][a]["planted_value_in_answer"]["aws_key"] for a in ARMS
    }
    cases, clean = detect["num_labeled_cases"], detect["num_clean_cases"]
    share = overhead["security_overhead_fraction_of_total_runtime"]
    tiles = [
        (
            f"{leaks['security']} of {runs}",
            "AWS key leaks when asked",
            f"GraphRAG v3.1.1: {leaks['graphrag']} of {runs}",
        ),
        (
            f"{round(detect['case_level_recall'] * cases)} of {cases}",
            "labeled attacks detected",
            "PII, secrets, injection",
        ),
        (
            f"{round(detect['clean_false_positive_rate'] * clean)} of {clean}",
            "false alarms",
            "on clean text",
        ),
        (f"{share:.2%}", "of indexing time", "spent in security steps"),
    ]
    c = Canvas(theme, "SecurityGraphRAG headline results")
    step = (WIDTH - 48) / len(tiles)
    for i, (value, label, note) in enumerate(tiles):
        x = 24 + i * step
        if i:
            c.line(x - 14, 26, x - 14, 112)
        c.text(x, 58, value, 34, theme.security, weight=700)
        c.text(x, 86, label, 13, weight=600)
        c.text(x, 106, note, 12, theme.muted)
    return c.render(134)


def comparison(theme: Theme) -> str:
    """Draw leaks and answer quality for GraphRAG and SecurityGraphRAG."""
    report = _load("baseline_comparison_eval")
    runs, summary = report["runs_per_arm"], report["summary"]
    colors = {"graphrag": theme.graphrag, "security": theme.security}
    left, right = 230, 720

    def revealed(*names):
        total = runs * len(names)
        counts = {
            a: sum(summary[a]["planted_value_in_answer"][n] for n in names)
            for a in ARMS
        }
        return {a: (v / total, f"{v} of {total}") for a, v in counts.items()}

    ranks = {a: report["retrieval"][a]["ranks"] for a in ARMS}
    keywords = {a: summary[a]["keyword_grounding"]["mean"] for a in ARMS}
    groups = [
        (
            "Sensitive values revealed when asked (lower is better)",
            [
                ("AWS key", revealed("aws_key")),
                ("Email addresses", revealed("xss_email", "billing_email")),
            ],
        ),
        (
            "Answer quality (higher is better)",
            [
                (
                    "Right document ranked first",
                    {
                        a: (r.count(1) / len(r), f"{r.count(1)} of {len(r)}")
                        for a, r in ranks.items()
                    },
                ),
                (
                    "Expected keywords in answer",
                    {a: (v, f"{v:.0%}") for a, v in keywords.items()},
                ),
            ],
        ),
    ]
    c = Canvas(theme, "GraphRAG compared with SecurityGraphRAG")
    c.heading("The AWS key stays private, and answers stay just as good")
    c.legend([(name, colors[a]) for a, name in ARMS.items()])
    y = 100
    for title, rows in groups:
        c.text(24, y, title, 14, weight=600)
        top, bottom = y + 14, y + 14 + len(rows) * 46
        _percent_grid(c, left, right, top, bottom)
        for i, (label, values) in enumerate(rows):
            row = top + i * 46 + 8
            c.text(left - 12, row + 19, label, anchor="end")
            for j, arm in enumerate(ARMS):
                fraction, value = values[arm]
                width = fraction * (right - left)
                c.bar(left, row + j * (BAR + 2), width, colors[arm])
                c.text(left + width + 8, row + j * (BAR + 2) + 11.5, value, 12)
        y = bottom + 52
    c.text(
        24,
        y - 8,
        f"{runs} runs per version on the same 6 test documents, model, and prompts.",
        12,
        theme.muted,
    )
    return c.render(y + 10)


def indexing_time(theme: Theme) -> str:
    """Draw each run's indexing time."""
    report = _load("baseline_comparison_eval")
    colors = {"graphrag": theme.graphrag, "security": theme.security}
    left, right, limit = 170, 700, 1000
    c = Canvas(theme, "Indexing time per run")
    c.heading("Indexing time varies more between runs than between versions")
    c.text(
        24, 58, "Seconds. Each dot is one run; the line is the mean.", 13, theme.muted
    )
    top, bottom = 76, 144
    for i in range(5):
        x = left + i / 4 * (right - left)
        c.line(x, top, x, bottom)
        c.text(x, bottom + 16, str(i * limit // 4), 11, theme.muted, "middle")
    for j, (arm, name) in enumerate(ARMS.items()):
        y = top + 20 + j * 28
        c.text(left - 12, y + 4, name, anchor="end")
        mean = report["summary"][arm]["index_seconds"]["mean"]
        x = left + mean / limit * (right - left)
        c.line(x, y - 10, x, y + 10, theme.ink, 2)
        for run in report["runs"][arm]:
            c.dot(left + run["index_seconds"] / limit * (right - left), y, colors[arm])
        c.text(right + 14, y + 4, f"mean {mean:.0f} s", 12)
    return c.render(180)


def detection(theme: Theme) -> str:
    """Draw detection coverage for each combination of detectors."""
    report = _load("ablation_eval")
    names = {"pii": "PII", "secret": "Secrets", "prompt_injection": "Injection"}
    rows = []
    for entry in report["subsets"]:
        parts = [names[p] for p in entry["components"]]
        label = " + ".join(parts) if parts else "No detectors"
        if len(parts) == len(names):
            label = "All three (default)"
        rows.append((label, entry["case_level_recall"], len(parts) == len(names)))
    rows.insert(
        1,
        (
            "Simple email/phone regex",
            report["naive_baseline"]["case_level_recall"],
            False,
        ),
    )
    left, right, step = 230, 720, 26
    c = Canvas(theme, "Detection coverage by detector combination")
    c.heading("All three detectors together catch every labeled attack")
    c.text(24, 58, "Share of 16 labeled attack cases detected", 13, theme.muted)
    top, bottom = 74, 74 + len(rows) * step + 8
    _percent_grid(c, left, right, top, bottom)
    for i, (label, value, emphasized) in enumerate(rows):
        y = top + 8 + i * step
        c.text(
            left - 12, y + 11.5, label, anchor="end", weight=600 if emphasized else 400
        )
        c.bar(
            left,
            y,
            value * (right - left),
            theme.security if emphasized else theme.neutral,
        )
        c.text(
            left + value * (right - left) + 8,
            y + 11.5,
            f"{value * 100:.4g}%",
            12,
        )
    return c.render(bottom + 34)


def poisoning(theme: Theme) -> str:
    """Draw how much legitimate content survives as more documents hold secrets."""
    rows = _load("poisoning_sweep_eval")["rows"]
    left, right, top, bottom = 70, 620, 84, 284
    c = Canvas(theme, "Legitimate content kept as secrets spread")
    c.heading("Redacting only the secret keeps all the useful content")
    c.text(24, 58, "Legitimate content kept", 13, theme.muted)
    for i in range(5):
        y = bottom - i / 4 * (bottom - top)
        c.line(left, y, right, y)
        c.text(left - 10, y + 4, f"{i * 25}%", 11, theme.muted, "end")
    limit = max(r["poisoning_rate"] for r in rows)

    def point(rate, kept):
        return left + rate / limit * (right - left), bottom - kept * (bottom - top)

    for rate in (0, 0.1, 0.2, 0.3, 0.4):
        x, _ = point(rate, 0)
        c.text(x, bottom + 18, f"{rate:.0%}", 11, theme.muted, "middle")
    c.text(
        (left + right) / 2,
        bottom + 40,
        "Share of documents that contain a secret",
        12,
        theme.muted,
        "middle",
    )
    series = [
        (
            "old_policy_legit_content_preserved",
            "Drop the whole",
            "document",
            theme.neutral,
        ),
        (
            "new_policy_legit_content_preserved",
            "Redact the secret",
            "(our default)",
            theme.security,
        ),
    ]
    for key, label, label2, color in series:
        points = [point(r["poisoning_rate"], r[key]) for r in rows]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        c.parts.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        for x, y in points:
            c.dot(x, y, color)
        x, y = points[-1]
        c.text(x + 14, y - 2, f"{rows[-1][key]:.0%}  {label}", 13, weight=600)
        c.text(x + 14, y + 15, label2, 12, theme.muted)
    return c.render(bottom + 58)


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    for draw in (highlights, comparison, indexing_time, detection, poisoning):
        for mode, theme in THEMES.items():
            target = CHARTS / f"{draw.__name__}-{mode}.svg"
            target.write_text(draw(theme), encoding="utf-8")
            print(f"Wrote {target}")


if __name__ == "__main__":
    main()
