"""
Reader of the task audit reports of documentation/task_audit, shared by the figure scripts of the audit tutorials
(audit_tutorials/figures/<series>/figures.py): it splits a report into its priority overview table, its finding
sections (### B1., ### L2., ...) and its verified non-issues, then reads the numbers the narration quotes out of those
sections with the patterns of each series, so that every number of the audit videos comes from the report it explains
and a change of the report changes the video, or stops the build when the number is gone. The facts it returns are
written to facts.json by audit_tutorials/figures/make_figures.py and quoted by the storyboards as {{<series>.<name>}}.
"""

import re

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

# Heading of a finding section, such as "### B1. Default configuration_example.yaml points ..."
FINDING_HEADING_PATTERN = re.compile(pattern=r"^### ([A-Z]+[0-9]+[a-z]?)\. (.*)$", flags=re.MULTILINE)

# Heading of a top-level section of a report, such as "## Verified Non-Issues"
SECTION_HEADING_PATTERN = re.compile(pattern=r"^## (.*)$", flags=re.MULTILINE)

# Row of the priority overview table: ID, category, severity, status, location, summary
OVERVIEW_ROW_PATTERN = re.compile(pattern=r"^\| ([A-Z]+[0-9]+[a-z]?) \| ([^|]*) \| ([^|]*) \| ([^|]*) \| ([^|]*) \| (.*) \|$",
                                  flags=re.MULTILINE)

# Categories of the findings, by the first letter of their identifier, in the order of the videos
FINDING_CATEGORIES = {"B": "Bugs", "L": "Accuracy and convergence", "M": "Metrics and evaluation",
                      "P": "Speed and memory"}

# Item of a grouped section (medium and low-severity findings without an overview row), such as
# "- **`count_split_pairs` ignores `label_dictionary` (`split_description.py:67-88`, Medium, Confirmed):** Counts ..."
GROUPED_ITEM_PATTERN = re.compile(pattern=r"^- \*\*(.*?)\*\*", flags=re.MULTILINE)

# Labels of the bullets of a finding written on its own (severity, location, mechanism, fix...), which a section
# without overview row holding one medium or low-severity finding uses instead of a list of findings
FINDING_FIELD_LABELS = ("Severity:", "Status:", "Location:", "Mechanism:", "Fix:", "Fixes:", "Evidence:", "Impact:")

# Kinds of fact read from a pattern: a number as written, a whole number, a rate written in percent and kept between
# 0 and 1 for the percent format of the builder, a difference in points kept between -1 and 1 for its points format,
# or the text matched
FACT_KINDS = ("number", "integer", "percent", "points", "text")


def read_report(report_path: Path) -> Dict[str, Any]:
    """
    Reads one audit report into the parts the figure scripts of its series look into: the rows of its priority
    overview table, the text of every finding section under its identifier, the items of its grouped sections (the
    medium and low-severity findings gathered under one heading without an overview row), the text of its verified
    non-issues and the whole text.

    Args:
        report_path (Path): The audit report, e.g. documentation/task_audit/sequence_comparison.md.

    Returns:
        Dict[str, Any]: The 'overview' rows by identifier ('category', 'severity', 'status', 'location', 'summary'),
            the 'sections' text by identifier with their 'titles', the 'grouped' item titles by identifier of the
            sections without an overview row, the 'non_issues' text (empty when the report has none) and the 'text' of
            the report.

    Raises:
        FileNotFoundError: If the report does not exist.
        ValueError: If the report has no overview row or no finding section, an overview row without section, or a
            section without overview row that lists no item.
    """
    if not report_path.is_file():
        raise FileNotFoundError(f"No audit report at {report_path}: the audit tutorials read documentation/task_audit.")
    text = report_path.read_text(encoding="utf-8")

    # Rows of the priority overview table, the first table of the report
    overview = {match.group(1): {"category": match.group(2).strip(), "severity": match.group(3).strip(),
                                 "status": match.group(4).strip(), "location": match.group(5).strip(),
                                 "summary": match.group(6).strip()}
                for match in OVERVIEW_ROW_PATTERN.finditer(string=text)}

    # Every finding section runs from its heading to the next finding or top-level heading
    boundaries = sorted([match.start() for match in FINDING_HEADING_PATTERN.finditer(string=text)] +
                        [match.start() for match in SECTION_HEADING_PATTERN.finditer(string=text)] + [len(text)])
    sections, titles = {}, {}
    for match in FINDING_HEADING_PATTERN.finditer(string=text):
        end = next(boundary for boundary in boundaries if boundary > match.start())
        sections[match.group(1)] = text[match.start():end]
        titles[match.group(1)] = match.group(2).strip()

    # Verified non-issues, the last section of most reports
    non_issues = ""
    for match in SECTION_HEADING_PATTERN.finditer(string=text):
        if match.group(1).strip() == "Verified Non-Issues":
            end = next(boundary for boundary in boundaries if boundary > match.start())
            non_issues = text[match.start():end]

    if not overview or not sections:
        raise ValueError(f"{report_path} has {len(overview)} overview rows and {len(sections)} finding sections; the "
                         f"audit tutorials expect both.")
    missing_sections = sorted(set(overview) - set(sections))
    if missing_sections:
        raise ValueError(f"{report_path}: the findings {missing_sections} have an overview row but no section.")

    # Sections without overview row hold one medium or low-severity finding written like the others (its bullets
    # labelled Severity, Location...), counted as one item named by its title, or gather several as bold items
    grouped = {}
    for identifier in sorted(set(sections) - set(overview)):
        items = [item.strip() for item in GROUPED_ITEM_PATTERN.findall(string=sections[identifier])]
        if any(item.startswith(FINDING_FIELD_LABELS) for item in items):
            grouped[identifier] = [titles[identifier]]
        else:
            grouped[identifier] = items
    empty_groups = [identifier for identifier, items in grouped.items() if not items]
    if empty_groups:
        raise ValueError(f"{report_path}: the sections {empty_groups} have no overview row and no '- **...**' item.")
    return {"overview": overview, "sections": sections, "titles": titles, "grouped": grouped,
            "non_issues": non_issues, "text": text}


def convert_value(written: str, kind: str) -> Any:
    """
    Converts a value written in a report into the value of a fact: digits grouped by spaces or commas joined, the
    minus sign of the reports read, rates and differences in percent brought between 0 and 1.

    Args:
        written (str): The value as the report writes it, e.g. "1 200", "+6.88", "97.50" or "−0.34".
        kind (str): One of FACT_KINDS.

    Returns:
        Any: The value: a float, an int, or the text for the kind 'text'.

    Raises:
        ValueError: If the kind is unknown or the value is not a number for a numeric kind.
    """
    if kind not in FACT_KINDS:
        raise ValueError(f"Unknown fact kind {kind!r}, expected one of {FACT_KINDS}.")
    if kind == "text":
        return written.strip()

    # Digits grouped by three with spaces or commas, a typographic minus and an explicit plus sign
    cleaned = written.replace(" ", "").replace(" ", "").replace(" ", "").replace(",", "")
    cleaned = cleaned.replace("−", "-").replace("+", "")
    try:
        value = float(cleaned)
    except ValueError as error:
        raise ValueError(f"{written!r} is not a number, needed for a fact of kind {kind!r}.") from error
    if kind == "integer":
        if not value.is_integer():
            raise ValueError(f"{written!r} is not a whole number, needed for a fact of kind 'integer'.")
        return int(value)
    if kind in ("percent", "points"):
        return round(value / 100.0, 6)
    return value


def extract_fact(report: Dict[str, Any], place: str, pattern: str, kind: str) -> Any:
    """
    Reads one number or text out of a report: the first capture group of the pattern, searched in the section of a
    finding, in its overview row ('overview:<ID>'), in the verified non-issues ('non_issues') or in the whole report
    ('report'). Every match of the pattern in that place must give the same value, so that a pattern too loose to tell
    two numbers apart stops the build instead of quoting the wrong one.

    Args:
        report (Dict[str, Any]): The report read by read_report.
        place (str): A finding identifier ('B1'), 'overview:<ID>', 'non_issues' or 'report'.
        pattern (str): A regular expression with one capture group, the value.
        kind (str): One of FACT_KINDS.

    Returns:
        Any: The value of the fact (convert_value).

    Raises:
        KeyError: If the finding or its overview row does not exist.
        ValueError: If the pattern does not match, or matches values that differ.
    """
    # Text the pattern is searched in
    if place == "report":
        searched = report["text"]
    elif place == "non_issues":
        searched = report["non_issues"]
    elif place.startswith("overview:"):
        row = report["overview"][place.split(sep=":", maxsplit=1)[1]]
        searched = " | ".join(row.values())
    else:
        searched = report["sections"][place]

    values = [convert_value(written=match.group(1), kind=kind)
              for match in re.finditer(pattern=pattern, string=searched, flags=re.DOTALL)]
    if not values:
        raise ValueError(f"The pattern {pattern!r} matches nothing in {place} of the report: the report changed, "
                         f"update the pattern or the storyboard quoting it.")
    if len(set(map(str, values))) > 1:
        raise ValueError(f"The pattern {pattern!r} matches different values in {place}: {values}; make it precise "
                         f"enough to read one number.")
    return values[0]


def build_scorecard(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Counts the findings of a report for the scorecard of its first chapter: how many priority findings (rows of the
    overview table) per category (bugs, accuracy and convergence, metrics and evaluation, speed and memory), how many
    medium and low-severity items its grouped sections add per category, how many priority findings were measured on
    the GB10 GPU (their status naming GB10 or the PyTorch version run there) and how many read in the code only, how
    many refuted, revised, nuanced or recalibrated by those measurements, and how many verified non-issues the report
    lists.

    Args:
        report (Dict[str, Any]): The report read by read_report.

    Returns:
        Dict[str, Any]: The facts 'scorecard.<name>': the priority count of every category ('bugs'...) and its grouped
            item count ('bugs_grouped'...), the lists of category names and counts for a bar chart, the measured,
            static and refuted counts, the non-issue count and the totals.
    """
    identifiers = sorted(report["overview"])
    category_counts = {name: sum(1 for identifier in identifiers if identifier[0] == letter)
                       for letter, name in FINDING_CATEGORIES.items()}
    grouped_counts = {name: sum(len(items) for identifier, items in report["grouped"].items() if identifier[0] == letter)
                      for letter, name in FINDING_CATEGORIES.items()}
    statuses = [report["overview"][identifier]["status"] for identifier in identifiers]
    measured = sum(1 for status in statuses if re.search(pattern=r"GB10|PyTorch", string=status))
    refuted = sum(1 for status in statuses
                  if re.search(pattern=r"refuted|revised|nuanced|calibrated|minor on", string=status, flags=re.IGNORECASE))
    non_issue_count = len(re.findall(pattern=r"^- ", string=report["non_issues"], flags=re.MULTILINE))

    facts = {}
    for key, count, grouped_count in zip(["bugs", "accuracy", "metrics", "speed"], category_counts.values(),
                                         grouped_counts.values(), strict=True):
        facts[f"scorecard.{key}"] = count
        facts[f"scorecard.{key}_grouped"] = grouped_count
    facts.update({"scorecard.total": len(identifiers), "scorecard.grouped_total": sum(grouped_counts.values()),
                  "scorecard.measured": measured,
                  "scorecard.static": len(identifiers) - measured, "scorecard.refuted_or_revised": refuted,
                  "scorecard.non_issues": non_issue_count,
                  "scorecard.category_names": list(category_counts),
                  "scorecard.category_counts": list(category_counts.values()),
                  "scorecard.category_count_labels": [str(count) for count in category_counts.values()],
                  "scorecard.grouped_counts": list(grouped_counts.values()),
                  "scorecard.grouped_count_labels": [str(count) for count in grouped_counts.values()]})
    return facts


def build_series_facts(report_path: Path, fact_patterns: Dict[str, Tuple[str, str, str]],
                       derive_facts: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Builds every fact of one audit series: the scorecard of its report, the severity and status of every finding
    ('<ID>.severity', '<ID>.status', for the chips of the scenes), then every number of FACT_PATTERNS of the series,
    and the facts the series derives from them (lists for the bar charts).

    Args:
        report_path (Path): The audit report of the series.
        fact_patterns (Dict[str, Tuple[str, str, str]]): For every fact name, the place, pattern and kind given to
            extract_fact.
        derive_facts (Optional[Callable[[Dict[str, Any]], Dict[str, Any]]]): A function of the series building more
            facts from the facts read, such as the values of a bar chart, under names of their own, called with its
            argument named 'facts'. Defaults to None (none).

    Returns:
        Dict[str, Any]: The facts of the series, by name.
    """
    report = read_report(report_path=report_path)
    facts = build_scorecard(report=report)

    # Severity and status of every finding, as the overview table writes them
    for identifier, row in report["overview"].items():
        facts[f"{identifier}.severity"] = row["severity"]
        facts[f"{identifier}.status"] = row["status"]

    # The numbers the narration quotes, each read from its place in the report
    for name, (place, pattern, kind) in fact_patterns.items():
        facts[name] = extract_fact(report=report, place=place, pattern=pattern, kind=kind)
    if derive_facts is not None:
        facts.update(derive_facts(facts=facts))
    return facts
