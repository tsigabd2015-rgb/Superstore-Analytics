"""Shared order-date filter used by the public dashboard pages."""

from __future__ import annotations

from datetime import date

from dashboard.components.filters import (
    SHARED_ORDER_DATE_NAMESPACE,
    dataset_widget_key,
    interpret_order_date_selection,
)


def test_shared_date_key_is_stable_and_separate_from_a_page_namespace() -> None:
    shared = dataset_widget_key(SHARED_ORDER_DATE_NAMESPACE, "order_dates", "dataset-1")
    again = dataset_widget_key(SHARED_ORDER_DATE_NAMESPACE, "order_dates", "dataset-1")
    sales = dataset_widget_key("sales", "order_dates", "dataset-1")
    other_dataset = dataset_widget_key(SHARED_ORDER_DATE_NAMESPACE, "order_dates", "dataset-2")
    assert shared == again
    assert shared.startswith("shared_order_dates_order_dates_")
    assert shared != sales
    assert shared != other_dataset


def test_date_selection_keeps_the_full_range_and_rejects_invalid_ranges() -> None:
    earliest = date(2014, 1, 3)
    latest = date(2017, 12, 30)
    assert interpret_order_date_selection((earliest, latest), earliest=earliest, latest=latest) == (
        "ok",
        (earliest, latest),
    )
    assert interpret_order_date_selection(earliest, earliest=earliest, latest=earliest) == (
        "ok",
        (earliest, earliest),
    )
    assert interpret_order_date_selection((earliest,), earliest=earliest, latest=latest)[0] == "incomplete"
    assert interpret_order_date_selection((earliest, None), earliest=earliest, latest=latest)[0] == "incomplete"
    assert interpret_order_date_selection(None, earliest=earliest, latest=latest)[0] == "incomplete"
    assert interpret_order_date_selection((latest, earliest), earliest=earliest, latest=latest)[0] == "reversed"
    assert interpret_order_date_selection(
        (date(2013, 12, 31), latest),
        earliest=earliest,
        latest=latest,
    )[0] == "outside"
    assert interpret_order_date_selection(
        (earliest, date(2018, 1, 1)),
        earliest=earliest,
        latest=latest,
    )[0] == "outside"
