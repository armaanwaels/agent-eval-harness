from summary import summarize


def test_one_paid_order(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text("order_id,region,amount_cents,status\n1,west,700,paid\n", encoding="utf-8")
    assert summarize(path) == {"west": {"orders": 1, "amount_cents": 700}}
