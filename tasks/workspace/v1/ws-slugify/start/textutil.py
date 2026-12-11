"""Small text helpers."""


def slugify(title):
    """Turn a title into a URL slug."""
    return title.lower().replace(" ", "-")
