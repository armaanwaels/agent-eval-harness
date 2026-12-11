from textutil import slugify


def test_runs_of_spaces_become_one_hyphen():
    assert slugify("  Spaces   everywhere  ") == "spaces-everywhere"


def test_punctuation_is_dropped():
    assert slugify("Q3 Report: Sales & Costs!") == "q3-report-sales-costs"


def test_no_hyphen_at_either_end():
    assert slugify("--Leading and trailing--") == "leading-and-trailing"


def test_a_slug_stays_the_same():
    assert slugify("already-a-slug") == "already-a-slug"


def test_tabs_and_new_lines():
    assert slugify("Tabs\tand\nnew lines") == "tabs-and-new-lines"


def test_only_ascii_letters_and_digits_are_kept():
    assert slugify("Café n° 7") == "caf-n-7"


def test_empty_title():
    assert slugify("") == ""
