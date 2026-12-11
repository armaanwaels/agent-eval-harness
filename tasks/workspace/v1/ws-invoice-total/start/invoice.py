"""Invoice arithmetic. Amounts are whole cents."""


def invoice_total(lines, tax_rate):
    """Total of an invoice in cents, tax included.

    lines: a list of (quantity, unit_price_cents) pairs.
    tax_rate: the tax as decimal text, for example "0.2" for 20 percent.
    """
    subtotal = 0
    for quantity, price in lines:
        subtotal += price
    return round(subtotal * (1 + float(tax_rate)))
