"""Settings handling."""


def merge(base, override):
    """Merge two settings mappings. Values in override win."""
    result = dict(base)
    result.update(override)
    return result
