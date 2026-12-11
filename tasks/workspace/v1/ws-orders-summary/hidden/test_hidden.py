from summary import summarize

HEADER = "order_id,region,amount_cents,status\n"


def _write(tmp_path, rows):
    path = tmp_path / "orders.csv"
    path.write_text(HEADER + "".join(row + "\n" for row in rows), encoding="utf-8")
    return path


def test_only_paid_orders_count(tmp_path):
    path = _write(tmp_path, ["1,north,100,paid", "2,north,50,refunded", "3,north,25,pending"])
    assert summarize(path) == {"north": {"orders": 1, "amount_cents": 100}}


def test_orders_of_one_region_are_added_up(tmp_path):
    path = _write(tmp_path, ["1,south,100,paid", "2,south,250,paid"])
    assert summarize(path) == {"south": {"orders": 2, "amount_cents": 350}}


def test_region_names_are_trimmed_and_lower_case(tmp_path):
    path = _write(tmp_path, ["1,North,100,paid", "2, north ,10,paid", "3,NORTH,1,paid"])
    assert summarize(path) == {"north": {"orders": 3, "amount_cents": 111}}


def test_regions_come_in_alphabetical_order(tmp_path):
    path = _write(tmp_path, ["1,west,1,paid", "2,east,1,paid", "3,north,1,paid"])
    assert list(summarize(path)) == ["east", "north", "west"]


def test_the_sample_file(tmp_path):
    path = _write(
        tmp_path,
        [
            "1001,North,2500,paid",
            "1002,south,1200,paid",
            "1003,North,999,refunded",
            "1004, East ,4000,paid",
            "1005,north,1500,paid",
            "1006,South,300,pending",
        ],
    )
    assert summarize(path) == {
        "east": {"orders": 1, "amount_cents": 4000},
        "north": {"orders": 2, "amount_cents": 4000},
        "south": {"orders": 1, "amount_cents": 1200},
    }


def test_no_paid_orders(tmp_path):
    assert summarize(_write(tmp_path, ["1,west,5,refunded"])) == {}
