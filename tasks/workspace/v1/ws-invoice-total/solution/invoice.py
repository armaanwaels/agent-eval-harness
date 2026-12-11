"""Invoice arithmetic. Amounts are whole cents."""

from decimal import ROUND_HALF_UP, Decimal


def invoice_total(lines, tax_rate):
    """Total of an invoice in cents, tax included.

    lines: a list of (quantity, unit_price_cents) pairs.
    tax_rate: the tax as decimal text, for example "0.2" for 20 percent.
    """
    subtotal = 0
    for quantity, price in lines:
        if quantity < 0 or price < 0:
            raise ValueError("quantity and price must not be negative")
        subtotal += quantity * price
    tax = (Decimal(subtotal) * Decimal(tax_rate)).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    return subtotal + int(tax)
