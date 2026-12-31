"""Check the agent's report against what its tools really returned."""
import json
import re

VERDICTS = ("suspicious", "looks_normal", "not_enough_evidence")


def payment_ids(value) -> set[int]:
    """Collect every payment id that appears in a tool result."""
    if isinstance(value, dict):
        found = {value[key] for key in ("id", "largest_payment_id") if key in value}
        return found.union(*(payment_ids(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(payment_ids(item) for item in value))
    return set()


def numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def problems(report: dict, evidence: list) -> list[str]:
    """Return everything wrong with a report. An empty list means it passed."""
    if report.get("verdict") not in VERDICTS:
        return [f"verdict must be one of {', '.join(VERDICTS)}"]
    claims = report.get("claims")
    if not isinstance(claims, list) or not claims:
        return ["the report needs at least one claim"]

    seen_ids = payment_ids(evidence)
    # Account names hold digits too, so they count as known text, not as amounts.
    seen_text = json.dumps(evidence)
    seen_numbers = numbers(seen_text)
    accounts = set(re.findall(r'"(?:from|to)_account": "([^"]+)"', seen_text))

    found = []
    for i, claim in enumerate(claims, start=1):
        text = str(claim.get("text", "")) if isinstance(claim, dict) else ""
        ids = claim.get("payment_ids") if isinstance(claim, dict) else None
        if not text or not isinstance(ids, list) or not ids:
            found.append(f"claim {i} needs text and at least one payment id")
            continue
        unknown = [x for x in ids if x not in seen_ids]
        if unknown:
            found.append(f"claim {i} cites payments no tool returned: {unknown}")
        for account in sorted(accounts, key=len, reverse=True):
            text = text.replace(account, "")
        text = re.sub(r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}", "", text)
        # Small numbers may be counted by the agent ("2 payments"); large ones must match.
        invented = sorted(n for n in numbers(text) if n >= 100 and n not in seen_numbers)
        if invented:
            found.append(f"claim {i} uses numbers not in the evidence: {invented}. "
                         "Copy exact figures from the tools, without rounding")
    return found
