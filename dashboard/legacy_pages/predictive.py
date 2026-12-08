"""Monthly sales forecasting for the active dataset."""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import render_forecast_chart, render_series_chart
from dashboard.components.export import render_csv_downloads
from dashboard.components.filters import restore_widget, retain_widget
from dashboard.components.header import render_heading
from dashboard.components.kpi import render_kpi_cards
from dashboard.components.tables import render_data_table
from dashboard.customer_prediction_data import (
    ALL_CUSTOMERS,
    DEFAULT_HORIZON_DAYS,
    DEFAULT_MIN_PRIOR_ORDERS,
    DEFAULT_MIN_TRAIN_SNAPSHOTS,
    DEFAULT_OBSERVATION_DAYS,
    PREDICTED_NO_PURCHASE,
    PREDICTED_PURCHASE,
    SALES_ABOVE_ZERO,
    SALES_ZERO,
    CustomerPredictionRun,
    PurchasePresentation,
    ValuePresentation,
    comparison_table,
    customer_cache_key,
    load_customer_predictions,
    present_future_sales,
    present_purchase,
)
from dashboard.overview_data import ChartSeries
from dashboard.page_support import render_as_standalone
from dashboard.product_demand_data import (
    ALL_PRODUCTS,
    DEFAULT_MIN_TRAIN,
    ProductCatalog,
    ProductFocus,
    category_choices,
    load_product_catalog,
    present_product_selection,
    product_cache_key,
    sub_category_choices,
)
from dashboard.reliability_data import catalog_reliability, purchase_reliability, reliability_lines, value_reliability
from dashboard.predictive_data import (
    DEFAULT_HORIZON,
    DEFAULT_MISSING_POLICY,
    DEFAULT_SEASON,
    MISSING_POLICIES,
    ForecastView,
    comparison_frame,
    forecast_cache_key,
    format_amount,
    format_metric,
    load_forecast,
)
from dashboard.state import ActiveDataset, get_active_dataset, get_analytics_cache
from src.predictive.advanced_models import package_availability
from src.predictive.config import PredictiveBudget, budget_for_mode
from src.predictive.capabilities import detect_predictive_capabilities

_POLICY_LABELS = [label for label, _flag in MISSING_POLICIES]


def render() -> None:
    """Render monthly sales and product quantity forecasts for the active dataset."""
    render_heading(
        "Models",
        "Predictive Analytics",
        "Monthly sales, product quantity, and customer predictions for the validated dataset. Other page filters are not applied.",
    )
    dataset = get_active_dataset()
    if dataset is None:
        _empty_state()
        return
    budget = _training_budget(dataset.dataset_id)
    _advanced_model_note()
    if budget.mode != "standard":
        st.caption(
            "Resource-constrained training is on. Advanced models are skipped, at most 250 products are evaluated, "
            "and fitting stops after 120 seconds. Skipped candidates stay in the comparison."
        )
    _render_sales(dataset, budget)
    _render_product_demand(dataset, budget)
    _render_customer_predictions(dataset, budget)


def _training_budget(dataset_id: str) -> PredictiveBudget:
    key = restore_widget("predictive", "budget", dataset_id, "Standard", allowed=("Standard", "Resource-constrained"))
    choice = str(st.selectbox("Training budget", ["Standard", "Resource-constrained"], key=key))
    retain_widget("predictive", "budget", dataset_id)
    return budget_for_mode("resource_constrained" if choice == "Resource-constrained" else "standard")


def _render_sales(dataset: ActiveDataset, budget: PredictiveBudget) -> None:
    """Render the monthly sales forecast. Product demand follows separately."""
    capability = next(
        item for item in detect_predictive_capabilities(dataset.frame) if item.name == "sales_forecasting"
    )
    if not capability.available:
        _unavailable(capability.message)
        return
    horizon, season, fill_missing = _configuration(dataset.dataset_id)
    view = _load(dataset.dataset_id, dataset.frame, horizon, season, fill_missing, budget)
    _overview(view)
    _show_reliability(view.reliability)
    if view.status == "error":
        _forecast_error(view)
        return
    if view.status != "forecast":
        _limitation(view)
        return
    render_forecast_chart(view.history_periods, view.history_sales, view.future_periods, view.future_sales)
    _comparison(view)
    _holdout(view)
    _forecast_table(view)
    for warning in view.warnings:
        if warning != view.selection_reason:
            st.caption(warning)


def _render_product_demand(dataset: ActiveDataset, budget: PredictiveBudget) -> None:
    st.markdown("**Product Demand Forecasting**")
    st.caption(
        "Monthly quantity by product. These figures are forecasts of recorded quantity. "
        "They are not inventory requirements or guaranteed customer demand."
    )
    capability = next(
        item
        for item in detect_predictive_capabilities(dataset.frame)
        if item.name == "product_demand_forecasting"
    )
    if not capability.available:
        with st.container(border=True):
            st.markdown("**Product demand forecasting is unavailable**")
            st.markdown(capability.message)
        return
    horizon, season, min_train, fill_missing = _product_configuration(dataset.dataset_id)
    catalog = _load_products(dataset.dataset_id, dataset.frame, horizon, season, min_train, fill_missing, budget)
    _product_overview(catalog)
    product_reliability = catalog_reliability(catalog.result)
    _show_catalog_reliability(product_reliability)
    if catalog.status == "error":
        st.error(catalog.error_message or "Product demand could not be prepared.")
        return
    product_id, product_name, category, sub_category = _product_filters(dataset.dataset_id, catalog)
    focus = present_product_selection(
        catalog,
        product_id=product_id,
        product_name=product_name,
        category=category,
        sub_category=sub_category,
    )
    st.caption(
        "The counts above include every identified product. "
        "The chart, model scores, holdout, and forecast rows below follow the product selection."
    )
    if focus.matched == 0:
        st.info("No products match this selection.")
        _product_exports(focus)
        return
    _product_eligibility(focus)
    if focus.forecasted == 0:
        st.info(
            "No selected product has enough safe history for this horizon and training length. "
            "The eligibility table explains each exclusion. "
            "Filled zeros are unobserved periods, not verified zero demand."
        )
        for warning in catalog.warnings:
            st.caption(warning)
        _product_exports(focus)
        return
    st.markdown(f"**{focus.product_id or focus.product_name}**")
    if focus.product_name and focus.product_id:
        st.caption(focus.product_name)
    st.caption(f"Selected forecasting model: {focus.selected_label}. {focus.selection_reason}")
    if product_reliability is not None:
        match = next(
            (
                item
                for item in product_reliability.products
                if item.product_id == focus.product_id and item.product_name == focus.product_name
            ),
            None,
        )
        if match is not None:
            _show_reliability(match.result)
    render_forecast_chart(
        focus.history_periods,
        focus.history_quantity,
        focus.future_periods,
        focus.future_quantity,
        title="Historical quantity and forecast",
        chart_key="Historical quantity and forecast",
        value_name="Quantity",
        history_name="Observed quantity",
        future_name="Forecast quantity",
        caption=(
            "The solid line is observed monthly quantity. The dashed line is the future forecast. "
            "Filled months are breaks in the historical line and are not verified zero demand. "
            "This forecast has no prediction interval."
        ),
    )
    st.markdown("**Product model comparison**")
    st.caption(
        "Scores use the expanding windows before the final holdout. "
        "A lower mean WAPE is preferred. Undefined metrics are shown as N/A."
    )
    render_data_table(focus.model_table, empty_message="No candidate model was scored.")
    st.markdown("**Product final holdout**")
    st.caption("The final holdout was not used to select the model.")
    render_kpi_cards(
        (
            ("Product holdout MAE", format_metric(focus.holdout_mae, "amount"), None),
            ("Product holdout RMSE", format_metric(focus.holdout_rmse, "amount"), None),
            ("Product holdout WAPE", format_metric(focus.holdout_wape, "rate"), None),
            ("Product holdout MAPE", format_metric(focus.holdout_mape, "rate"), None),
            ("Product holdout R²", format_metric(focus.holdout_r2, "score"), None),
            ("Product holdout period", _period_label(focus.holdout_periods), "Reserved after model selection."),
        )
    )
    st.markdown("**Product forecast table**")
    render_data_table(focus.forecast_table, empty_message="No future months were forecast.")
    for warning in catalog.warnings:
        st.caption(warning)
    _product_exports(focus)


def _product_configuration(dataset_id: str) -> tuple[int, int, int, bool]:
    st.markdown("**Product forecast configuration**")
    horizon_key = restore_widget("demand", "horizon", dataset_id, DEFAULT_HORIZON, allowed=tuple(range(1, 13)))
    horizon = int(st.number_input("Product forecast horizon (months)", min_value=1, max_value=12, step=1, key=horizon_key))
    retain_widget("demand", "horizon", dataset_id)
    season_key = restore_widget("demand", "season", dataset_id, DEFAULT_SEASON, allowed=tuple(range(1, 37)))
    season = int(st.number_input("Product seasonal period (months)", min_value=1, max_value=36, step=1, key=season_key))
    retain_widget("demand", "season", dataset_id)
    train_key = restore_widget("demand", "min_train", dataset_id, DEFAULT_MIN_TRAIN, allowed=tuple(range(1, 37)))
    min_train = int(st.number_input("Minimum training months", min_value=1, max_value=36, step=1, key=train_key))
    retain_widget("demand", "min_train", dataset_id)
    policy_key = restore_widget("demand", "missing", dataset_id, DEFAULT_MISSING_POLICY, allowed=tuple(_POLICY_LABELS))
    policy = str(st.selectbox("Missing product months", _POLICY_LABELS, key=policy_key))
    retain_widget("demand", "missing", dataset_id)
    st.caption(
        "The default training length is 12 months, the same default as the seasonal period. "
        "It is not lowered to qualify more products. "
        "Choose Fill missing months with zero only when those months should enter the series. "
        "A filled zero is an unobserved period, not verified zero demand."
    )
    return horizon, season, min_train, dict(MISSING_POLICIES)[policy]


def _load_products(
    dataset_id: str,
    frame: object,
    horizon: int,
    season: int,
    min_train: int,
    fill_missing: bool,
    budget: PredictiveBudget | None = None,
) -> ProductCatalog:
    cache = get_analytics_cache()
    mode = "standard" if budget is None else budget.mode
    key = product_cache_key(dataset_id, horizon, season, min_train, fill_missing, mode)
    found = cache.get(key)
    if isinstance(found, ProductCatalog):
        return found
    with st.spinner("Fitting product demand forecasts..."):
        return load_product_catalog(cache, dataset_id, frame, horizon, season, min_train, fill_missing, budget)  # type: ignore[arg-type]


def _product_overview(catalog: ProductCatalog) -> None:
    render_kpi_cards(
        (
            ("Identified products", str(catalog.identified), "Every product assessed for this configuration."),
            ("Eligible products", str(catalog.eligible), "Enough safe history for this horizon and training length."),
            ("Products forecasted", str(catalog.forecasted), "A model was selected."),
            ("Products excluded", str(catalog.excluded), "See the eligibility reasons."),
            ("Product identity conflicts", str(catalog.conflicts), "Ids with more than one name. They are not merged."),
            ("Products with missing periods", str(catalog.missing_periods), "Gaps inside the product's own history."),
            ("Products with insufficient history", str(catalog.insufficient_history), "Too few observed months."),
            (
                "Products with negative quantities",
                str(catalog.negative_quantity_products),
                "At least one observed month with a negative quantity.",
            ),
        )
    )


def _product_filters(dataset_id: str, catalog: ProductCatalog) -> tuple[str, str, str, str]:
    st.markdown("**Product selection**")
    id_key = restore_widget("demand", "product_id", dataset_id, "")
    product_id = str(st.text_input("Product ID", key=id_key)).strip()
    retain_widget("demand", "product_id", dataset_id)
    name_key = restore_widget("demand", "product_name", dataset_id, "")
    product_name = str(st.text_input("Product name", key=name_key)).strip()
    retain_widget("demand", "product_name", dataset_id)
    categories = category_choices(catalog)
    category_key = restore_widget("demand", "category", dataset_id, ALL_PRODUCTS, allowed=categories)
    category = str(st.selectbox("Product category", categories, key=category_key))
    retain_widget("demand", "category", dataset_id)
    subcategories = sub_category_choices(catalog)
    sub_key = restore_widget("demand", "sub_category", dataset_id, ALL_PRODUCTS, allowed=subcategories)
    sub_category = str(st.selectbox("Product sub-category", subcategories, key=sub_key))
    retain_widget("demand", "sub_category", dataset_id)
    return product_id, product_name, category, sub_category


def _product_eligibility(focus: ProductFocus) -> None:
    st.markdown("**Product eligibility**")
    st.caption("Excluded products stay in this table with the engine's reason. A short history is not filled in to force a forecast.")
    render_data_table(focus.eligibility_table, empty_message="No products match this selection.")


def _product_exports(focus: ProductFocus) -> None:
    render_csv_downloads(
        (
            ("Download product forecasts", "product_demand_forecast.csv", focus.forecast_csv),
            ("Download product eligibility", "product_eligibility.csv", focus.eligibility_csv),
            ("Download product identity conflicts", "product_identity_conflicts.csv", focus.conflict_csv),
            ("Download product model evaluation", "product_model_evaluation.csv", focus.model_csv),
            ("Download product holdout results", "product_holdout.csv", focus.holdout_csv),
        ),
        caption=(
            "The forecast file contains future product quantities for the current selection only. "
            "Historical months are not included. Eligibility and conflicts follow that same selection, "
            "while the counts above remain the full catalog. "
            "Nothing is written to disk."
        ),
    )


def _render_customer_predictions(dataset: ActiveDataset, budget: PredictiveBudget) -> None:
    st.markdown("**Customer predictions**")
    st.caption(
        "Purchase probability and predicted future customer sales use the same observation window and horizon. "
        "A purchase class is a prediction, not a confirmed future order. "
        "Predicted future customer sales are the sales total inside that horizon. They are not lifetime value."
    )
    purchase_capability = next(
        item for item in detect_predictive_capabilities(dataset.frame) if item.name == "customer_purchase_prediction"
    )
    value_capability = next(
        item for item in detect_predictive_capabilities(dataset.frame) if item.name == "customer_value_analysis"
    )
    if not purchase_capability.available or not value_capability.available:
        with st.container(border=True):
            st.markdown("**Customer prediction is unavailable**")
            st.markdown(purchase_capability.message if not purchase_capability.available else value_capability.message)
        return
    observation, horizon, frequency, min_prior, min_train = _customer_configuration(dataset.dataset_id)
    run = _load_customers(
        dataset.dataset_id, dataset.frame, observation, horizon, frequency, min_prior, min_train, budget
    )
    if run.status == "error":
        st.error(run.error_message or "Customer predictions could not be prepared.")
        return
    _customer_reliability(run)
    customer_id, purchase_class, sales_group = _customer_filters(dataset.dataset_id)
    st.caption(
        "The summary counts use every modelled customer. "
        "The charts, tables, and downloads follow the customer filter and do not refit the models."
    )
    purchase = present_purchase(run, customer_id=customer_id, predicted_class=purchase_class)
    value = present_future_sales(run, dataset.frame, customer_id=customer_id, sales_group=sales_group)
    _render_purchase_section(run, purchase)
    _render_value_section(run, value)


def _customer_configuration(dataset_id: str) -> tuple[int, int, str, int, int]:
    st.markdown("**Customer prediction settings**")
    observation_key = restore_widget(
        "customer",
        "observation",
        dataset_id,
        DEFAULT_OBSERVATION_DAYS,
        allowed=tuple(range(30, 366)),
    )
    observation = int(
        st.number_input("Observation window (days)", min_value=30, max_value=365, step=1, key=observation_key)
    )
    retain_widget("customer", "observation", dataset_id)
    horizon_key = restore_widget(
        "customer",
        "horizon",
        dataset_id,
        DEFAULT_HORIZON_DAYS,
        allowed=tuple(range(30, 366)),
    )
    horizon = int(st.number_input("Prediction horizon (days)", min_value=30, max_value=365, step=1, key=horizon_key))
    retain_widget("customer", "horizon", dataset_id)
    frequency_key = restore_widget("customer", "frequency", dataset_id, "Monthly", allowed=("Monthly",))
    st.selectbox("Snapshot frequency", ["Monthly"], key=frequency_key)
    retain_widget("customer", "frequency", dataset_id)
    prior_key = restore_widget(
        "customer",
        "min_prior",
        dataset_id,
        DEFAULT_MIN_PRIOR_ORDERS,
        allowed=tuple(range(1, 6)),
    )
    min_prior = int(st.number_input("Minimum prior orders", min_value=1, max_value=5, step=1, key=prior_key))
    retain_widget("customer", "min_prior", dataset_id)
    train_key = restore_widget(
        "customer",
        "min_train",
        dataset_id,
        DEFAULT_MIN_TRAIN_SNAPSHOTS,
        allowed=tuple(range(1, 13)),
    )
    min_train = int(
        st.number_input("Minimum training snapshot dates", min_value=1, max_value=12, step=1, key=train_key)
    )
    retain_widget("customer", "min_train", dataset_id)
    st.caption(
        "Both models use these settings. The default observation window is 180 days and the default horizon is 90 days. "
        "Minimum history stays at 0 days, so one prior order is enough. "
        "The defaults are not shortened to qualify more customers. "
        "Monthly snapshots are the supported frequency."
    )
    return observation, horizon, "month", min_prior, min_train


def _load_customers(
    dataset_id: str,
    frame: object,
    observation: int,
    horizon: int,
    frequency: str,
    min_prior: int,
    min_train: int,
    budget: PredictiveBudget | None = None,
) -> CustomerPredictionRun:
    cache = get_analytics_cache()
    mode = "standard" if budget is None else budget.mode
    key = customer_cache_key(dataset_id, observation, horizon, frequency, 0, min_prior, min_train, None, mode)
    found = cache.get(key)
    if isinstance(found, CustomerPredictionRun):
        return found
    status = st.empty()

    def _progress(message: str) -> None:
        status.caption(message)

    with st.spinner("Fitting customer purchase and future sales models..."):
        run = load_customer_predictions(
            cache,
            dataset_id,
            frame,  # type: ignore[arg-type]
            observation_days=observation,
            horizon_days=horizon,
            snapshot_frequency=frequency,
            min_history_days=0,
            min_prior_orders=min_prior,
            min_train_snapshots=min_train,
            budget=budget,
            progress=_progress,
        )
    status.empty()
    return run


def _customer_filters(dataset_id: str) -> tuple[str, str, str]:
    st.markdown("**Customer display filter**")
    id_key = restore_widget("customer", "customer_id", dataset_id, "")
    customer_id = str(st.text_input("Prediction customer ID", key=id_key)).strip()
    retain_widget("customer", "customer_id", dataset_id)
    class_options = (ALL_CUSTOMERS, PREDICTED_PURCHASE, PREDICTED_NO_PURCHASE)
    class_key = restore_widget("customer", "purchase_class", dataset_id, ALL_CUSTOMERS, allowed=class_options)
    purchase_class = str(st.selectbox("Predicted purchase class", class_options, key=class_key))
    retain_widget("customer", "purchase_class", dataset_id)
    sales_options = (ALL_CUSTOMERS, SALES_ABOVE_ZERO, SALES_ZERO)
    sales_key = restore_widget("customer", "sales_group", dataset_id, ALL_CUSTOMERS, allowed=sales_options)
    sales_group = str(st.selectbox("Predicted future sales group", sales_options, key=sales_key))
    retain_widget("customer", "sales_group", dataset_id)
    return customer_id, purchase_class, sales_group


def _customer_reliability(run: CustomerPredictionRun) -> None:
    st.warning(
        "Experimental models. A selected candidate had the best score on earlier snapshots. "
        "That is not evidence the prediction is reliable, and it is not a marketing action. "
        "On the Sample Superstore extract, purchase holdout ROC-AUC was about 0.513 and "
        "future-sales holdout WAPE was about 1.273 with R² about -0.028. "
        "Those figures describe that extract. Metrics below are for the active dataset."
    )


def _render_purchase_section(run: CustomerPredictionRun, view: PurchasePresentation) -> None:
    st.markdown("**Customer purchase prediction**")
    st.caption("Each row is a prediction for the future horizon. It is not a confirmed purchase.")
    _show_reliability(purchase_reliability(run.purchase))
    purchase = run.purchase
    assessed = 0 if purchase is None else purchase.quality.modelled_customers
    predicted = 0 if purchase is None else len(purchase.predictions)
    render_kpi_cards(
        (
            ("Customers assessed", str(assessed), "Customers eligible for these snapshot rules."),
            ("Customers receiving predictions", str(predicted), "Future snapshot scored by the selected model."),
            ("Predicted purchasers", str(view.purchasers), "Predicted class is purchase. This is not confirmed."),
            ("Predicted non-purchasers", str(view.non_purchasers), "Predicted class is no purchase."),
            (
                "Average purchase probability",
                format_metric(view.average_probability, "rate"),
                "Mean probability across every modelled customer.",
            ),
            (
                "Positive-class proportion",
                format_metric(view.positive_proportion, "rate"),
                "Share of labelled snapshots whose outcome was a purchase.",
            ),
        )
    )
    for note in view.notes:
        st.caption(note)
    if purchase is None or purchase.status != "prediction":
        st.info(purchase.selection_reason if purchase is not None else "Purchase predictions are unavailable.")
        return
    if view.matched == 0:
        st.info("No customers match this purchase filter.")
        return
    _customer_chart(
        "Purchase probability distribution",
        "column",
        view.probability_bins,
        view.probability_counts,
        "Probability band",
        "Customers",
        "Bands count customers in the current filter. They are predicted probabilities.",
    )
    _customer_chart(
        "Predicted purchase classes",
        "column",
        view.class_labels,
        view.class_counts,
        "Predicted class",
        "Customers",
        "Counts follow the current filter.",
    )
    _customer_chart(
        "Holdout purchase classes",
        "column",
        view.holdout_labels,
        view.holdout_counts,
        "Holdout class",
        "Customers",
        "Actual and predicted classes on the final holdout. The holdout was not used to select the model.",
    )
    st.markdown("**Purchase model evaluation**")
    st.caption("Validation scores come from earlier snapshot dates. Holdout scores were calculated once after selection.")
    render_kpi_cards(
        (
            ("Purchase model", view.selected_label or "Unavailable", purchase.selection_reason),
            (
                "Validation F1",
                format_metric(view.validation_f1, "score"),
                "F1 at the reporting threshold on earlier snapshot dates. The model is selected by average precision.",
            ),
            (
                "Decision threshold",
                "Unavailable" if view.decision_threshold is None else f"{view.decision_threshold:.1f}",
                "Chosen by balanced accuracy on earlier dates. It is a reporting choice, not a universal optimum.",
            ),
            ("Validation Brier score", format_metric(view.validation_brier, "score"), "Lower is better. Earlier dates only."),
            ("Holdout Brier score", format_metric(view.holdout_brier, "score"), "Final holdout only. Lower is better."),
            ("Holdout log loss", format_metric(view.holdout_log_loss, "score"), "Final holdout only. N/A when undefined."),
            (
                "Holdout calibration error",
                format_metric(view.holdout_calibration_error, "score"),
                "Average gap between predicted probability and the purchase rate inside probability bins.",
            ),
            ("Holdout accuracy", format_metric(view.holdout_accuracy, "rate"), "Final holdout only."),
            ("Holdout precision", format_metric(view.holdout_precision, "score"), "Positive class. N/A when undefined."),
            ("Holdout recall", format_metric(view.holdout_recall, "score"), "Positive class. N/A when undefined."),
            ("Holdout F1", format_metric(view.holdout_f1, "score"), "Positive class. N/A when undefined."),
            ("Holdout ROC-AUC", format_metric(view.holdout_roc_auc, "score"), "N/A when a ranking is undefined."),
            (
                "Holdout average precision",
                format_metric(view.holdout_average_precision, "score"),
                "N/A when a ranking is undefined.",
            ),
        )
    )
    if view.calibration_note:
        st.caption(view.calibration_note)
    with st.expander("Decision threshold comparison"):
        st.caption(
            "Each row uses earlier validation dates only. The reporting choice maximises balanced accuracy. "
            "Ties stay closer to 0.5. No cost-benefit weights are available, so this is not a universal optimum."
        )
        render_data_table(view.threshold_table, empty_message="A threshold comparison is unavailable.")
    with st.expander("Holdout ranking and lift"):
        st.caption(
            "Precision, recall, and lift at the top 10 percent and 20 percent of the final holdout. "
            "Lift is the slice purchase rate divided by the holdout purchase rate. It is not a causal marketing effect."
        )
        render_data_table(view.ranking_table, empty_message="Ranking metrics are unavailable for this holdout.")
    with st.expander("Purchase candidate comparison"):
        render_data_table(
            comparison_table(purchase.comparison, purchase.selected_model),
            empty_message="No purchase candidate was scored.",
        )
    st.markdown("**Purchase holdout confusion matrix**")
    st.caption(
        "A false positive is a customer predicted to purchase who did not. "
        "A false negative is a customer who purchased and was predicted not to."
    )
    render_data_table(view.confusion, empty_message="The final holdout confusion matrix is unavailable.")
    st.markdown("**Purchase prediction table**")
    st.caption("Sorted by purchase probability. These rows are predictions, not confirmed future purchases.")
    render_data_table(view.table, empty_message="No purchase predictions match this filter.")
    render_csv_downloads(
        (("Download purchase predictions", "customer_purchase_predictions.csv", view.csv),),
        caption=(
            "The file contains the filtered future purchase predictions. "
            "Customer names are not included. Nothing is written to disk."
        ),
    )


def _render_value_section(run: CustomerPredictionRun, view: ValuePresentation) -> None:
    st.markdown("**Predicted future customer sales**")
    st.caption("The amount is predicted sales inside the horizon. It is not lifetime value, profit, or an inventory requirement.")
    _show_reliability(value_reliability(run.value))
    value = run.value
    assessed = 0 if value is None else value.quality.modelled_customers
    predicted = 0 if value is None else len(value.predictions)
    render_kpi_cards(
        (
            ("Sales customers assessed", str(assessed), "Customers eligible for these snapshot rules."),
            ("Sales customers receiving predictions", str(predicted), "Future snapshot scored by the selected model."),
            (
                "Total predicted future sales",
                format_metric(view.total_predicted_sales, "amount"),
                "Sum across every modelled customer.",
            ),
            (
                "Average predicted future sales",
                format_metric(view.average_predicted_sales, "amount"),
                "Mean of the predicted horizon totals.",
            ),
            (
                "Median predicted future sales",
                format_metric(view.median_predicted_sales, "amount"),
                "Median of the predicted horizon totals.",
            ),
            (
                "Customers with zero predicted future sales",
                str(view.zero_predictions),
                "A zero prediction is a model output, not proof of no demand.",
            ),
        )
    )
    for note in view.notes:
        st.caption(note)
    if value is None or value.status != "prediction":
        st.info(value.selection_reason if value is not None else "Future sales predictions are unavailable.")
        return
    if view.matched == 0:
        st.info("No customers match this future-sales filter.")
        return
    _customer_chart(
        "Predicted future sales distribution",
        "column",
        view.sales_bins,
        view.sales_counts,
        "Predicted sales band",
        "Customers",
        "Bands follow the current filter.",
    )
    _customer_chart(
        "Top predicted future sales",
        "bar",
        view.top_labels,
        view.top_sales,
        "Customer ID",
        "Predicted future sales",
        "The ten highest predicted horizon totals in the current filter. Customer names are not shown.",
    )
    if view.segment_labels:
        _customer_chart(
            "Predicted future sales by segment",
            "column",
            view.segment_labels,
            view.segment_sales,
            "Segment",
            "Predicted future sales",
            "Totals use a consistent segment for each customer id.",
        )
    elif view.segment_note:
        st.caption(view.segment_note)
    st.markdown("**Future sales model evaluation**")
    st.caption("Validation WAPE comes from earlier snapshot dates. Holdout scores were calculated once after selection.")
    render_kpi_cards(
        (
            ("Future sales model", view.selected_label or "Unavailable", value.selection_reason),
            ("Validation WAPE", format_metric(view.validation_wape, "rate"), "Mean WAPE on earlier snapshot dates."),
            ("Future sales holdout MAE", format_metric(view.holdout_mae, "amount"), "Final holdout only."),
            ("Future sales holdout RMSE", format_metric(view.holdout_rmse, "amount"), "Final holdout only."),
            ("Future sales holdout WAPE", format_metric(view.holdout_wape, "rate"), "N/A when the actual total is zero."),
            ("Future sales holdout MAPE", format_metric(view.holdout_mape, "rate"), "N/A when an actual value is zero."),
            ("Future sales holdout R²", format_metric(view.holdout_r2, "score"), "N/A when the actuals do not vary."),
            (
                "Holdout actual sales",
                format_metric(view.holdout_actual_total, "amount"),
                "Sum of actual future sales on the final holdout.",
            ),
            (
                "Holdout predicted sales",
                format_metric(view.holdout_predicted_total, "amount"),
                "Sum of predictions on the same holdout customers.",
            ),
            (
                "Baseline validation WAPE",
                format_metric(view.baseline_wape, "rate"),
                f"{view.baseline_label or 'Spend rate'} on the earlier snapshot dates.",
            ),
        )
    )
    if value.beats_baseline:
        st.caption(f"{view.selected_label} beat the spend-rate baseline on earlier snapshot dates. The holdout was not used for that choice.")
    else:
        st.caption(
            "The spend-rate baseline is retained. Ridge, the random forest, and the two-stage model did not beat it "
            "often enough on earlier snapshot dates."
        )
    if view.two_stage_note:
        st.caption(view.two_stage_note)
    st.markdown("**Holdout error by future-sales group**")
    render_data_table(view.group_table, empty_message="Group errors are unavailable.")
    with st.expander("Future sales candidate comparison"):
        render_data_table(
            comparison_table(value.comparison, value.selected_model),
            empty_message="No future-sales candidate was scored.",
        )
    st.markdown("**Future sales prediction table**")
    st.caption("Sorted by predicted future sales. These amounts are predictions for one horizon, not lifetime value.")
    render_data_table(view.table, empty_message="No future-sales predictions match this filter.")
    render_csv_downloads(
        (("Download future sales predictions", "customer_future_sales_predictions.csv", view.csv),),
        caption=(
            "The file contains the filtered future-sales predictions. "
            "Customer names are not included. Nothing is written to disk."
        ),
    )


def _customer_chart(
    title: str,
    kind: str,
    labels: tuple[str, ...],
    values: tuple[float, ...],
    x_title: str,
    y_title: str,
    note: str,
) -> None:
    if not labels:
        return
    render_series_chart(
        ChartSeries(
            title=title,
            kind=kind,
            x=labels,
            y=values,
            x_title=x_title,
            y_title=y_title,
            color="#1F4E79",
            hover=tuple("" for _ in labels),
            note=note,
        )
    )


def _configuration(dataset_id: str) -> tuple[int, int, bool]:
    st.markdown("**Forecast configuration**")
    horizon_key = restore_widget(
        "predictive",
        "horizon",
        dataset_id,
        DEFAULT_HORIZON,
        allowed=tuple(range(1, 13)),
    )
    horizon = int(
        st.number_input("Forecast horizon (months)", min_value=1, max_value=12, step=1, key=horizon_key)
    )
    retain_widget("predictive", "horizon", dataset_id)
    season_key = restore_widget(
        "predictive",
        "season",
        dataset_id,
        DEFAULT_SEASON,
        allowed=tuple(range(1, 37)),
    )
    season = int(
        st.number_input("Seasonal period (months)", min_value=1, max_value=36, step=1, key=season_key)
    )
    retain_widget("predictive", "season", dataset_id)
    policy_key = restore_widget(
        "predictive",
        "missing",
        dataset_id,
        DEFAULT_MISSING_POLICY,
        allowed=tuple(_POLICY_LABELS),
    )
    policy = str(st.selectbox("Missing months", _POLICY_LABELS, key=policy_key))
    retain_widget("predictive", "missing", dataset_id)
    fill_missing = dict(MISSING_POLICIES)[policy]
    st.caption(
        "Missing months stay unresolved until you choose to fill them. "
        "A filled zero is not an observed sale. The forecast uses the whole active dataset."
    )
    return horizon, season, fill_missing


def _load(
    dataset_id: str,
    frame: object,
    horizon: int,
    season: int,
    fill_missing: bool,
    budget: PredictiveBudget | None = None,
) -> ForecastView:
    cache = get_analytics_cache()
    mode = "standard" if budget is None else budget.mode
    key = forecast_cache_key(dataset_id, horizon, season, fill_missing, mode)
    found = cache.get(key)
    if isinstance(found, ForecastView):
        return found
    with st.spinner("Fitting monthly sales forecasts..."):
        return load_forecast(cache, dataset_id, frame, horizon, season, fill_missing, budget)  # type: ignore[arg-type]


def _overview(view: ForecastView) -> None:
    render_kpi_cards(
        (
            ("Total historical sales", format_amount(view.historical_sales), "Every line in the active dataset."),
            (
                "Historical months",
                "Unavailable" if view.observed_months is None else str(view.observed_months),
                "Observed months. Filled months are not included.",
            ),
            ("Forecast horizon", str(view.horizon), "Future months requested."),
            (
                "Selected forecasting model",
                view.selected_label or "Unavailable",
                view.selection_reason,
            ),
            (
                "Forecasted total sales",
                format_amount(view.forecast_total),
                "Sum of future predictions. This is not historical sales.",
            ),
        )
    )


def _comparison(view: ForecastView) -> None:
    st.markdown("**Model comparison**")
    st.caption(
        "Scores use the expanding windows before the final holdout. "
        "The selected model has the lowest mean WAPE on those shared windows."
    )
    if not view.comparison:
        st.info("No candidate model was scored.")
        return
    render_data_table(comparison_frame(view.comparison), empty_message="No candidate model was scored.")


def _holdout(view: ForecastView) -> None:
    st.markdown("**Final holdout evaluation**")
    holdout = view.holdout
    if holdout is None or not holdout.available:
        st.info(view.selection_reason or "Final holdout evaluation is unavailable.")
        return
    st.caption(holdout.explanation)
    render_kpi_cards(
        (
            ("Holdout MAE", format_metric(holdout.mae, "amount"), None),
            ("Holdout RMSE", format_metric(holdout.rmse, "amount"), None),
            ("Holdout WAPE", format_metric(holdout.wape, "rate"), None),
            ("Holdout MAPE", format_metric(holdout.mape, "rate"), None),
            ("Holdout R²", format_metric(holdout.r2, "score"), None),
            ("Holdout period", _period_label(holdout.periods), "Reserved after model selection."),
        )
    )


def _forecast_table(view: ForecastView) -> None:
    st.markdown("**Forecast table**")
    if view.forecast_table.empty:
        st.info("No future months were forecast.")
        return
    render_data_table(view.forecast_table, empty_message="No future months were forecast.")
    render_csv_downloads(
        (("Download monthly forecast", "monthly_sales_forecast.csv", view.forecast_csv),),
        caption=(
            "The file contains the future monthly predictions only. "
            "Historical rows are not included. The canonical dataset stays in this session "
            "and is not written to disk."
        ),
    )


def _forecast_error(view: ForecastView) -> None:
    if view.error_code == "missing_periods":
        st.warning(view.error_message or "The monthly series has missing periods.")
        st.info(
            "Choose Fill missing months with zero to continue. "
            "Those zeros are unobserved and are not treated as recorded sales."
        )
        return
    st.error(view.error_message or "The monthly forecast could not be prepared.")


def _limitation(view: ForecastView) -> None:
    st.info(view.selection_reason or "This history cannot support a monthly forecast.")
    for warning in view.warnings:
        if warning != view.selection_reason:
            st.caption(warning)


def _period_label(periods: tuple[str, ...]) -> str:
    if not periods:
        return "Unavailable"
    if periods[0] == periods[-1]:
        return periods[0]
    return f"{periods[0]} to {periods[-1]}"


def _advanced_model_note() -> None:
    status = package_availability()
    missing = [f"{name}: {reason}" for name, reason in status.items() if reason]
    if missing:
        st.caption("Advanced candidates left out. " + " ".join(missing))
    else:
        st.caption(
            "XGBoost, LightGBM, and CatBoost are installed and included as candidates. "
            "They are not selected unless their validation score beats the simpler models. "
            "No class weights are applied."
        )


def _show_reliability(result: object) -> None:
    with st.container(border=True):
        st.markdown(f"**{getattr(result, 'task', 'Predictive')} reliability**")
        for line in reliability_lines(result):  # type: ignore[arg-type]
            st.caption(line)


def _show_catalog_reliability(catalog: object) -> None:
    if catalog is None:
        return
    with st.container(border=True):
        st.markdown("**Product demand reliability**")
        st.caption(f"Reliability status: {catalog.status_label}.")
        st.caption(catalog.reason)
        st.caption(
            "Reliability can differ by product. A forecast for one product does not make the other products reliable."
        )


def _empty_state() -> None:
    with st.container(border=True):
        st.markdown("**No active dataset**")
        st.write(
            "Upload a CSV or Excel export and validate it. Monthly sales forecasting uses that "
            "canonical table for this session and does not write the file to disk."
        )
        st.button("Open Data Upload", type="primary", on_click=_open_data_upload)


def _unavailable(reason: str) -> None:
    with st.container(border=True):
        st.markdown("**Monthly sales forecasting is unavailable**")
        st.markdown(reason)


def _open_data_upload() -> None:
    """Select Data Upload before the sidebar control is drawn again."""
    st.session_state["nav"] = "Data Upload"


if __name__ == "__main__":
    render_as_standalone(render)
