"""Small text helpers."""

import re


def slugify(title):
    """Turn a title into a URL slug."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
