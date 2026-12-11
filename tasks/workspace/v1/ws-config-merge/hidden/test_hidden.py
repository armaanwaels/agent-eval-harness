from config import merge


def test_nested_mappings_are_merged_key_by_key():
    base = {"db": {"host": "localhost", "port": 5432}, "debug": False}
    override = {"db": {"port": 6543}}
    assert merge(base, override) == {"db": {"host": "localhost", "port": 6543}, "debug": False}


def test_merging_goes_to_every_depth():
    base = {"a": {"b": {"c": 1, "d": 2}}}
    assert merge(base, {"a": {"b": {"d": 3}}}) == {"a": {"b": {"c": 1, "d": 3}}}


def test_none_removes_a_key():
    assert merge({"a": 1, "b": 2}, {"b": None}) == {"a": 1}
    assert merge({"a": {"x": 1, "y": 2}}, {"a": {"y": None}}) == {"a": {"x": 1}}


def test_lists_are_replaced_not_joined():
    assert merge({"tags": ["a", "b"]}, {"tags": ["c"]}) == {"tags": ["c"]}


def test_inputs_are_not_changed():
    base = {"db": {"host": "localhost"}}
    override = {"db": {"port": 1}}
    merge(base, override)
    assert base == {"db": {"host": "localhost"}}
    assert override == {"db": {"port": 1}}


def test_result_shares_nothing_with_the_inputs():
    base = {"db": {"host": "localhost"}, "tags": ["a"]}
    result = merge(base, {})
    result["db"]["host"] = "changed"
    result["tags"].append("b")
    assert base == {"db": {"host": "localhost"}, "tags": ["a"]}
