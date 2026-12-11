from invoice import invoice_total


def test_one_line():
    assert invoice_total([(1, 1000)], "0.2") == 1200
