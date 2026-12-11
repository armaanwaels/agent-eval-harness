"""Order reports."""

import csv


def summarize(path):
    """Read an orders CSV file and return the totals per region."""
    totals = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"].strip() != "paid":
                continue
            region = row["region"].strip().lower()
            entry = totals.setdefault(region, {"orders": 0, "amount_cents": 0})
            entry["orders"] += 1
            entry["amount_cents"] += int(row["amount_cents"])
    return {region: totals[region] for region in sorted(totals)}
