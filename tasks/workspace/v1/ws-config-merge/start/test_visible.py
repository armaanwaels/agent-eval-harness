from config import merge


def test_new_key_is_added():
    assert merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
