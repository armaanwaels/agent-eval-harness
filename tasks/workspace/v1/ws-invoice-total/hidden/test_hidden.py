import pytest

from invoice import invoice_total


def test_quantity_multiplies_the_price():
    assert invoice_total([(3, 250), (2, 199)], "0.2") == 1378


def test_tax_is_rounded_half_up_to_the_cent():
    assert invoice_total([(1, 5)], "0.1") == 6
    assert invoice_total([(1, 333)], "0.075") == 358


def test_result_is_a_whole_number():
    assert type(invoice_total([(2, 1000)], "0")) is int


def test_empty_invoice():
    assert invoice_total([], "0.2") == 0


def test_negative_quantity_is_refused():
    with pytest.raises(ValueError):
        invoice_total([(-1, 500)], "0.2")
