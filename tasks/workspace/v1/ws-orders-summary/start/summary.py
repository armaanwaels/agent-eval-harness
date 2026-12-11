"""Order reports."""

import csv


def summarize(path):
    """Read an orders CSV file and return the totals per region."""
    totals = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            totals[row["region"]] = int(row["amount_cents"])
    return totals
