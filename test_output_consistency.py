"""GoSales repeatability check. Run beside graph_runner.py with the project venv.

python test_output_consistency.py
python test_output_consistency.py --question 2 --runs 3

Uses the live workflow. The dated report contains generated SQL and answers.
Reference numbers below come from the December 2026 GoSales sample.
"""

import argparse
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import pandas as pd
from flask_app import result_tables


# Expected table sizes and summary facts are independent of the first response.
# Update these reference values if the underlying sales data changes.
CASES = {
    1: ("Show the top 5 retailers by revenue.",
        [5], ["Grand choix", "72704918.07"]),
    2: ("Show only the top 5 retailers in Canada by their share of revenue "
        "among Canadian retailers.",
        [5], ["VIP Department Stores", "287574015.42", "136499220.81", "47.47%", "17.69%"]),
    3: ("For every retailer, calculate its percentage contribution to total "
        "revenue, then identify the top 5 contributors.",
        [542, 5], ["Grand choix", "4691478696.50", "287195988.39", "6.12%", "1.55%"]),
    4: ("Show total sales quantity by country and tell me which rank Canada has.",
        [21], ["Canada", "5722733", "4"]),
}

# Compare equivalent measures even when the planner changes an alias.
# The report also checks the exact original column names and their order.
ALIASES = {
    "total_revenue": "revenue", "retailer_revenue": "revenue",
    "total_quantity": "quantity", "sales_quantity": "quantity",
    "total_sales_quantity": "quantity", "country_name": "country",
    "revenue_share": "share_of_total_pct", "revenue_pct": "share_of_total_pct",
    "percentage_contribution": "share_of_total_pct",
}


def summary_checks(answer, required, tables):
    """Allow different wording while checking for expected names and numbers."""
    text = " ".join(unicodedata.normalize("NFKC", answer).casefold().split())
    text = re.sub(r"(?<=\d),(?=\d)", "", text.replace("*", ""))
    text = re.sub(r"\s+%", "%", text)
    numbers = {(Decimal(num), unit) for num, unit in
               re.findall(r"(?<!\w)(-?\d+(?:\.\d+)?)(%?)", text)}
    issues = []
    for fact in required:
        if fact == "4":
            found = re.search(r"\b(?:rank(?:s|ed)?(?: at)?|position|no\.?)\s*#?4\b|"
                              r"\b(?:4th|fourth)\b|#4\b", text)
        elif fact[0].isdigit():
            found = (Decimal(fact.rstrip("%")), "%" if fact.endswith("%") else "") in numbers
        else:
            found = fact.casefold() in text
        if not found:
            issues.append("Check missing summary fact " + fact)
    if any(unicodedata.category(c) == "Sc" for c in text) or re.search(
        r"\b(?:usd|cad|inr|eur|gbp)\b", text
    ):
        issues.append("Unexpected currency")
    # Flag a repeated shortlist even when the model uses prose instead of bullets.
    names = [dict(record).get("retailer_name") or dict(record).get("country")
             for record in tables[-1]["rows"]]
    if len(names) > 1 and all(name and str(name).casefold() in text for name in names):
        issues.append("Summary repeats the ranked list")
    return issues


def normalize(value):
    if pd.isna(value):
        return None
    if pd.api.types.is_number(value):
        return round(Decimal(str(value)), 8)
    return str(value)


def snapshot(table):
    """Compare row contents separately from row order and alias changes."""
    df = table["df"]
    # Compare Flask's visible layout, but use numeric values for math checks.
    columns = table["columns"]
    names = [ALIASES.get(c.lower(), c.lower()) for c in map(str, df.columns)]
    if len(set(names)) != len(names):
        raise ValueError("Ambiguous columns after alias normalization: " + str(columns))
    rows = []
    for row in df.itertuples(index=False, name=None):
        rows.append(tuple(sorted(zip(names, map(normalize, row)))))
    return {
        "title": table["title"], "columns": columns, "names": names,
        "rows": rows, "size": len(rows),
    }


def compare(before, after):
    differences = []
    if len(before) != len(after):
        differences.append("Table count changed")
    for index, (old, new) in enumerate(zip(before, after), 1):
        prefix = f"Table {index}: "
        for field in ("title", "columns", "size"):
            if old[field] != new[field]:
                differences.append(prefix + field + " changed")
        if set(old["names"]) != set(new["names"]):
            differences.append(prefix + "different fields; review values manually")
        elif Counter(old["rows"]) != Counter(new["rows"]):
            differences.append(prefix + "record values or ranks changed")
        elif old["rows"] != new["rows"]:
            differences.append(prefix + "row order changed")
    return differences


def check_ranking(number, tables):
    """Verify rank order and known leaders, including Canada's position."""
    last = tables[-1]
    rows = [dict(row) for row in last["rows"]]
    issues = []
    if [row.get("rank") for row in rows] != list(range(1, len(rows) + 1)):
        issues.append("Missing ranks or unexpected rank order")
    measure = "quantity" if number == 4 else "revenue"
    values = [row.get(measure) for row in rows]
    if any(not isinstance(v, Decimal) for v in values) or values != sorted(values, reverse=True):
        issues.append("Check descending order or measure column")
    if number == 4:
        if len(rows) < 4 or rows[3].get("country") != "Canada" or values[3] != 5722733:
            issues.append("Expected Canada fourth with 5,722,733 units")
    else:
        leader = "VIP Department Stores" if number == 2 else "Grand choix"
        revenue = Decimal("50862063.60" if number == 2 else "72704918.07")
        if not rows or rows[0].get("retailer_name") != leader or values[0] != revenue:
            issues.append("Check leading retailer and revenue")
    if number in (2, 3):
        total = Decimal("287574015.42" if number == 2 else "4691478696.50")
        subtotal = Decimal("136499220.81" if number == 2 else "287195988.39")
        if any(not isinstance(v, Decimal) for v in values) or sum(values) != subtotal:
            issues.append("Check combined revenue of the top five")
        for table in tables:
            names = [dict(record).get("retailer_name") for record in table["rows"]]
            keys = [dict(record).get("retailer_key") for record in table["rows"]]
            ids = keys if "retailer_key" in table["names"] else names
            if None in ids or len(set(ids)) != len(ids):
                issues.append(f"Missing or duplicate retailers in {table['title']}")
            for record in table["rows"]:
                row = dict(record)
                share = row.get("share_of_total_pct")
                amount = row.get("revenue")
                if (share is None or amount is None or
                        abs(share - 100 * amount / total) > Decimal("0.005")):
                    issues.append(f"Check revenue shares in {table['title']}")
                    break
    return issues


def run_suite(run_question, numbers, runs, report):
    """Use the first completed result for each question as its comparison point."""
    review = []
    for number in numbers:
        question, sizes, facts = CASES[number]
        baseline = None
        print(f"\nQ{number} — {question}", file=report)
        for attempt in range(1, runs + 1):
            label = f"Q{number} run {attempt}"
            print(f"\nRunning {label} of {runs}...", flush=True)
            started = perf_counter()
            issues = []
            print(f"\n{label}", file=report)
            try:
                state = run_question(question)
                trace = state.get("trace") or {}
                answer = state.get("final_response") or ""
                print("LLM calls:", trace.get("calls", "unknown"), file=report)
                print("SQL:", state.get("sql_query"), file=report)
                print("Summary:", answer, file=report)
                if state.get("error"):
                    raise ValueError(state["error"])
                tables = [snapshot(t) for t in result_tables(state)]
                if not tables:
                    raise ValueError("No completed result table")
                for table in tables:
                    print(table["title"], table["size"], table["columns"], file=report)
                if [t["size"] for t in tables] != sizes:
                    issues.append(f"Expected table sizes {sizes}")
                issues.extend(summary_checks(answer, facts, tables))
                issues.extend(check_ranking(number, tables))
                if baseline is None:
                    baseline = tables
                    print("Comparison baseline", file=report)
                else:
                    issues.extend(compare(baseline, tables))
            except Exception as exc:
                issues.append(f"{type(exc).__name__}: {exc}")
            seconds = perf_counter() - started
            status = "REVIEW - " + " | ".join(issues) if issues else "PASS"
            if issues:
                review.append(f"{label}: {status}")
            line = f"{label} ({seconds:.2f}s) {status}"
            print(line)
            print(line, file=report, flush=True)

    summary = f"{len(review)} of {len(numbers) * runs} runs need review."
    for line in [summary, *review]:
        print(line)
        print(line, file=report)
    return int(bool(review))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", type=int, choices=CASES)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("Use at least two runs for a comparison.")

    # Import only on direct execution so test discovery never triggers live calls.
    from graph_runner import run_question

    numbers = [args.question] if args.question else list(CASES)
    path = Path("consistency_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".txt")
    print("Report:", path.resolve())
    with path.open("x", encoding="utf-8") as report:
        raise SystemExit(run_suite(run_question, numbers, args.runs, report))