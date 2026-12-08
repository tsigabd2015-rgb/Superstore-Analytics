"""Customer snapshot, purchase, and future-sales tests with known outcomes."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.predictive.customer_models import _fit_transform
from src.predictive.customer_snapshots import build_customer_snapshots
from src.predictive.exceptions import PredictiveDataError
from src.predictive.customer_models import predict_customer_purchase, predict_future_customer_value


def _lines(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    return frame


def _monthly_orders(
    customers: dict[str, str],
    *,
    start: str = "2024-01-10",
    end: str = "2024-12-10",
    sales: float = 10.0,
) -> pd.DataFrame:
    """`customers` maps an id to ``repeat`` or ``once``."""
    dates = pd.date_range(start, end, freq=pd.offsets.DateOffset(months=1))
    rows: list[dict[str, object]] = []
    for customer_id, pattern in customers.items():
        chosen = dates if pattern == "repeat" else dates[:1]
        for stamp in chosen:
            rows.append(
                {
                    "order_id": f"{customer_id}-{stamp.date()}",
                    "order_date": stamp,
                    "customer_id": customer_id,
                    "customer_name": f"Name {customer_id}",
                    "sales": sales,
                }
            )
    return _lines(rows)


def test_observation_and_outcome_windows_do_not_share_a_day() -> None:
    frame = _lines(
        [
            {"order_id": "H1", "order_date": "2024-01-15", "customer_id": "A", "sales": 5.0},
            {"order_id": "O1", "order_date": "2024-04-01", "customer_id": "A", "sales": 80.0},
            {"order_id": "E1", "order_date": "2024-04-30", "customer_id": "B", "sales": 1.0},
        ]
    )
    before = frame.copy()
    built = build_customer_snapshots(frame, observation_days=30, horizon_days=30, min_train_snapshots=1)
    april = built.snapshots.loc[built.snapshots["observation_date"] == pd.Timestamp("2024-04-01")].iloc[0]
    assert april["window_sales"] == 0
    assert april["historical_sales"] == 5
    assert april["future_sales"] == 80
    assert april["purchased"] == 1
    assert april["tenure_days"] == (pd.Timestamp("2024-04-01") - pd.Timestamp("2024-01-15")).days
    assert april["days_since_last_purchase"] == april["tenure_days"]
    assert np.isnan(april["average_days_between_orders"])
    assert "customer_id" not in built.feature_columns[1:]
    assert built.feature_columns[0] != "customer_id"
    assert all(pd.Timestamp(value).day == 1 for value in built.snapshots["observation_date"])
    assert built.quality.incomplete_snapshot_count == 0
    pd.testing.assert_frame_equal(frame, before)


def test_incomplete_outcome_is_not_labelled_as_a_non_purchase() -> None:
    frame = _lines(
        [
            {"order_id": "A1", "order_date": "2024-01-15", "customer_id": "A", "sales": 5.0},
            {"order_id": "A2", "order_date": "2024-03-20", "customer_id": "A", "sales": 1.0},
        ]
    )
    built = build_customer_snapshots(frame, observation_days=30, horizon_days=30, min_train_snapshots=1)
    dates = set(pd.to_datetime(built.snapshots["observation_date"]).dt.date)
    assert date(2024, 3, 1) not in dates
    assert built.quality.incomplete_snapshot_count >= 1
    february = built.snapshots.loc[built.snapshots["observation_date"] == pd.Timestamp("2024-02-01")].iloc[0]
    assert february["purchased"] == 0
    assert february["future_sales"] == 0


def test_gaps_frequency_products_and_missing_optional_fields_stay_explicit() -> None:
    frame = _lines(
        [
            {"order_id": "1", "order_date": "2024-01-01", "customer_id": "A", "sales": 10.0, "product_id": "P1", "category": "Chairs", "discount": 0.2, "quantity": 2.0},
            {"order_id": "1", "order_date": "2024-01-01", "customer_id": "A", "sales": 4.0, "product_id": "P2", "category": "Tables", "discount": np.nan, "quantity": 1.0},
            {"order_id": "2", "order_date": "2024-01-11", "customer_id": "A", "sales": 3.0, "product_id": "P1", "category": "Chairs", "discount": 0.0, "quantity": 1.0},
            {"order_id": "3", "order_date": "2024-01-31", "customer_id": "A", "sales": 7.0, "product_id": "P3", "category": "Chairs", "discount": 0.5, "quantity": 4.0},
            {"order_id": "4", "order_date": "2024-03-15", "customer_id": "A", "sales": 1.0, "product_id": "P1", "category": "Chairs", "discount": 0.0, "quantity": 1.0},
        ]
    )
    built = build_customer_snapshots(frame, observation_days=40, horizon_days=28, min_train_snapshots=1)
    february = built.snapshots.loc[built.snapshots["observation_date"] == pd.Timestamp("2024-02-01")].iloc[0]
    assert february["orders_in_window"] == 3
    assert february["purchase_frequency"] == pytest.approx(3 / 40)
    assert february["active_purchase_months"] == 1
    assert february["average_days_between_orders"] == pytest.approx(15)
    assert february["median_days_between_orders"] == pytest.approx(15)
    assert february["window_sales"] == pytest.approx(24)
    assert february["average_order_value"] == pytest.approx(8)
    assert february["distinct_products"] == 3
    assert february["product_diversity"] == pytest.approx(1)
    assert february["distinct_categories"] == 2
    assert february["average_discount"] == pytest.approx((0.2 + 0.0 + 0.5) / 3)
    assert february["average_quantity"] == pytest.approx((3 + 1 + 4) / 3)
    no_optional = frame.loc[:, ["order_id", "order_date", "customer_id", "sales"]]
    plain = build_customer_snapshots(no_optional, observation_days=40, horizon_days=28, min_train_snapshots=1)
    assert "historical_profit" not in plain.feature_columns
    assert "average_discount" not in plain.feature_columns
    assert "distinct_products" not in plain.feature_columns
    assert plain.quality.profit_available is False


def test_customer_identity_duplicates_and_undated_lines() -> None:
    frame = _lines(
        [
            {"order_id": "KEEP", "order_date": "2024-01-10", "customer_id": "A", "sales": 4.0},
            {"order_id": "KEEP", "order_date": "2024-01-10", "customer_id": pd.NA, "sales": 6.0},
            {"order_id": "AMB", "order_date": "2024-01-12", "customer_id": "A", "sales": 3.0},
            {"order_id": "AMB", "order_date": "2024-01-12", "customer_id": "B", "sales": 7.0},
            {"order_id": "MISS", "order_date": "2024-01-13", "customer_id": pd.NA, "sales": 9.0},
            {"order_id": "DUP", "order_date": "2024-01-20", "customer_id": "B", "sales": 5.0},
            {"order_id": "DUP", "order_date": "2024-01-20", "customer_id": "B", "sales": 5.0},
            {"order_id": "LATE", "order_date": "2024-04-20", "customer_id": "B", "sales": 1.0},
            {"order_id": "NODATE", "order_date": pd.NaT, "customer_id": "A", "sales": 100.0},
        ]
    )
    before = frame.copy()
    built = build_customer_snapshots(frame, observation_days=30, horizon_days=28, min_train_snapshots=1)
    february = built.snapshots.loc[
        (built.snapshots["observation_date"] == pd.Timestamp("2024-02-01")) & (built.snapshots["customer_id"] == "A")
    ].iloc[0]
    assert february["historical_sales"] == pytest.approx(10)
    bee = built.snapshots.loc[
        (built.snapshots["observation_date"] == pd.Timestamp("2024-02-01")) & (built.snapshots["customer_id"] == "B")
    ].iloc[0]
    assert bee["historical_sales"] == pytest.approx(10)
    assert built.quality.ambiguous_order_count == 1
    assert built.quality.missing_customer_id_lines == 1
    assert built.quality.duplicate_row_count == 1
    assert built.quality.undated_line_count == 1
    assert set(built.snapshots["customer_id"]) <= {"A", "B"}
    pd.testing.assert_frame_equal(frame, before)


def test_customer_subset_does_not_change_the_identified_count() -> None:
    frame = _monthly_orders({"A": "repeat", "B": "once"})
    built = build_customer_snapshots(
        frame,
        observation_days=30,
        horizon_days=28,
        min_train_snapshots=1,
        customer_ids=["A"],
    )
    assert built.quality.identified_customers == 2
    assert built.quality.modelled_customers == 1
    assert set(built.snapshots["customer_id"]) == {"A"}


def test_purchase_selection_uses_earlier_dates_and_reports_both_classes() -> None:
    customers = {f"A{index}": "repeat" for index in range(3)}
    customers.update({f"B{index}": "once" for index in range(3)})
    frame = _monthly_orders(customers)
    before = frame.copy()
    result = predict_customer_purchase(frame, observation_days=30, horizon_days=28, min_train_snapshots=2)
    assert result.status == "prediction"
    assert result.class_balance is not None
    assert result.class_balance.development_positive > 0
    assert result.class_balance.development_negative > 0
    scores = {item.model: item.primary_score for item in result.comparison if item.primary_score is not None}
    assert scores["logistic_regression"] > scores["purchase_rate"]
    best = max(scores.values())
    tied = [item.model for item in result.comparison if item.primary_score is not None and round(item.primary_score, 8) == round(best, 8)]
    assert result.selected_model == tied[0]
    assert result.final_holdout is not None
    assert max(result.holdout_training_dates) < result.final_holdout.observation_date
    assert result.final_holdout.observation_date not in result.holdout_training_dates
    assert "customer_name" not in result.predictions.columns
    assert "customer_id" not in result.feature_columns
    assert result.final_holdout.metrics.f1.value is not None
    assert result.final_holdout.confusion is not None
    pd.testing.assert_frame_equal(frame, before)


def test_single_class_development_does_not_use_the_holdout_to_select_a_model() -> None:
    frame = _lines(
        [
            {"order_id": "H", "order_date": "2024-01-15", "customer_id": "A", "sales": 5.0},
            {"order_id": "F", "order_date": "2024-10-15", "customer_id": "A", "sales": 9.0},
            {"order_id": "END", "order_date": "2024-10-31", "customer_id": "A", "sales": 1.0},
        ]
    )
    result = predict_customer_purchase(frame, observation_days=30, horizon_days=28, min_train_snapshots=1)
    assert result.status == "single_class"
    assert result.selected_model is None
    assert result.predictions.empty
    assert result.class_balance is not None
    assert result.class_balance.development_positive == 0
    assert result.class_balance.holdout_positive == 1


def test_holdout_score_ignores_holdout_labels_and_the_refit_uses_them() -> None:
    frame = _monthly_orders({"A": "repeat", "B": "once"}, end="2024-06-10")
    first = predict_customer_purchase(frame, observation_days=30, horizon_days=28, min_train_snapshots=1)
    assert first.selected_model == "purchase_rate"
    assert first.final_holdout is not None
    extra_day = pd.Timestamp(first.final_holdout.observation_date) + pd.offsets.DateOffset(days=10)
    assert extra_day <= frame["order_date"].max()
    changed = frame.copy()
    extra = _lines(
        [
            {
                "order_id": "NEW",
                "order_date": extra_day,
                "customer_id": "B",
                "customer_name": "Name B",
                "sales": 10.0,
            }
        ]
    )
    changed = pd.concat([changed, extra], ignore_index=True)
    second = predict_customer_purchase(changed, observation_days=30, horizon_days=28, min_train_snapshots=1)
    assert second.selected_model == first.selected_model
    assert second.final_holdout is not None
    assert second.final_holdout.probabilities == first.final_holdout.probabilities
    assert second.final_holdout.actual != first.final_holdout.actual
    assert list(second.predictions["predicted_purchase_probability"]) != list(first.predictions["predicted_purchase_probability"])
    scores = [item.primary_score for item in first.comparison]
    assert scores == [item.primary_score for item in second.comparison]


def test_training_embargo_keeps_overlapping_outcome_windows_out_of_the_fit() -> None:
    frame = _monthly_orders({"A": "repeat", "B": "once"})
    result = predict_customer_purchase(frame, observation_days=30, horizon_days=60, min_train_snapshots=1)
    assert result.status == "prediction"
    assert result.final_holdout is not None
    holdout = result.final_holdout.observation_date
    previous = (pd.Timestamp(holdout) - pd.DateOffset(months=1)).date()
    assert previous in result.embargoed_dates
    assert all(
        pd.Timestamp(stamp) + pd.offsets.DateOffset(days=60) <= pd.Timestamp(holdout)
        for stamp in result.holdout_training_dates
    )
    assert holdout not in result.holdout_training_dates
    assert result.validation_dates
    assert all(stamp < holdout for stamp in result.validation_dates)


def test_new_customers_are_scored_apart_from_customers_seen_in_training() -> None:
    frame = _monthly_orders({"A": "repeat", "B": "once"})
    extra = _lines(
        [
            {"order_id": "N", "order_date": "2024-11-20", "customer_id": "C", "sales": 4.0},
            {"order_id": "END", "order_date": "2024-12-28", "customer_id": "A", "sales": 4.0},
        ]
    )
    frame = pd.concat([frame, extra], ignore_index=True)
    result = predict_customer_purchase(frame, observation_days=30, horizon_days=28, min_train_snapshots=1)
    assert result.final_holdout is not None
    assert result.final_holdout.seen_customers is not None
    assert result.final_holdout.new_customers is not None
    assert result.final_holdout.seen_customers.sample_count > 0
    assert result.final_holdout.new_customers.sample_count == 1
    assert "C" in result.final_holdout.customer_ids


def test_future_sales_keeps_zeros_and_negative_sales() -> None:
    rows = [
        {"order_id": "A1", "order_date": "2024-01-10", "customer_id": "A", "sales": 10.0},
        {"order_id": "A2", "order_date": "2024-04-10", "customer_id": "A", "sales": -5.0},
        {"order_id": "B1", "order_date": "2024-01-10", "customer_id": "B", "sales": 8.0},
        {"order_id": "END", "order_date": "2024-05-20", "customer_id": "B", "sales": 1.0},
    ]
    frame = _lines(rows)
    built = build_customer_snapshots(frame, observation_days=40, horizon_days=28, min_train_snapshots=1)
    april = built.snapshots.loc[
        (built.snapshots["observation_date"] == pd.Timestamp("2024-04-01")) & (built.snapshots["customer_id"] == "A")
    ].iloc[0]
    assert april["purchased"] == 1
    assert april["future_sales"] == pytest.approx(-5)
    bee = built.snapshots.loc[
        (built.snapshots["observation_date"] == pd.Timestamp("2024-04-01")) & (built.snapshots["customer_id"] == "B")
    ].iloc[0]
    assert bee["purchased"] == 0
    assert bee["future_sales"] == 0
    result = predict_future_customer_value(frame, observation_days=40, horizon_days=28, min_train_snapshots=1)
    assert result.target_summary is not None
    assert result.target_summary.zero_count > 0
    assert result.target_summary.negative_count > 0
    assert result.quality.profit_available is False
    if result.final_holdout is not None:
        assert result.final_holdout.metrics.mae.value is not None
        if 0 in result.final_holdout.actual or any(np.isclose(result.final_holdout.actual, 0)):
            assert result.final_holdout.metrics.mape.value is None


def test_value_model_selection_reports_weak_scores_and_does_not_drop_zeros() -> None:
    customers = {f"A{index}": "repeat" for index in range(3)}
    customers.update({f"B{index}": "once" for index in range(3)})
    frame = _monthly_orders(customers, sales=10.0)
    result = predict_future_customer_value(frame, observation_days=30, horizon_days=28, min_train_snapshots=2)
    assert result.status == "prediction"
    assert result.final_holdout is not None
    assert 0 in result.final_holdout.actual or any(np.isclose(result.final_holdout.actual, 0))
    assert any(value > 0 for value in result.final_holdout.actual)
    assert result.final_holdout.metrics.mape.value is None
    assert result.final_holdout.metrics.mae.value is not None
    scores = {item.model: item.primary_score for item in result.comparison if item.primary_score is not None}
    assert "spend_rate" in scores
    if result.selected_model == "spend_rate":
        assert result.beats_baseline is False
    else:
        assert result.beats_baseline is True
        assert scores[result.selected_model] < scores["spend_rate"]
    assert result.group_scores
    assert "negative" in result.two_stage_note.lower()
    assert "lifetime" in " ".join(result.warnings).lower() or "not customer lifetime value" in " ".join(result.warnings).lower()
    assert result.predictions["predicted_future_sales"].notna().all()


def test_scaler_is_fit_on_training_rows_only() -> None:
    train = pd.DataFrame({"window_sales": [0.0, 1.0]})
    test = pd.DataFrame({"window_sales": [100.0]})
    _, transformed = _fit_transform(train, test, ("window_sales",))
    assert transformed[0, 0] > 10


def test_short_history_and_invalid_settings_do_not_invent_a_forecast() -> None:
    frame = _lines([{"order_id": "1", "order_date": "2024-01-10", "customer_id": "A", "sales": 5.0}])
    result = predict_customer_purchase(frame)
    assert result.status == "insufficient_history"
    assert result.predictions.empty
    assert result.selected_model is None
    with pytest.raises(PredictiveDataError) as exc:
        predict_future_customer_value(frame, snapshot_frequency="week")
    assert exc.value.code == "invalid_input"


def test_results_are_reproducible_and_the_source_frame_stays_unchanged() -> None:
    frame = _monthly_orders({"A": "repeat", "B": "once"}, end="2024-08-10")
    before = frame.copy()
    first = predict_customer_purchase(frame, observation_days=30, horizon_days=28, min_train_snapshots=1)
    second = predict_customer_purchase(frame, observation_days=30, horizon_days=28, min_train_snapshots=1)
    pd.testing.assert_frame_equal(first.predictions, second.predictions)
    assert first.selected_model == second.selected_model
    pd.testing.assert_frame_equal(frame, before)
