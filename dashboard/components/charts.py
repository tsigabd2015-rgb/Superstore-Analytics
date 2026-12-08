"""Chart containers.

``render_chart_slot`` reserves a card for a later page. ``render_series_chart``
draws one Plotly chart from values the analytics engines already calculated.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.overview_data import ChartSeries


def render_chart_slot(title: str, note: str) -> None:
    """Render an empty chart card."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(note)


def render_forecast_chart(
    history_periods: tuple[str, ...],
    history_sales: tuple[float | None, ...],
    future_periods: tuple[str, ...],
    future_sales: tuple[float, ...],
    *,
    title: str = "Historical sales and forecast",
    chart_key: str | None = None,
    value_name: str = "Sales",
    history_name: str = "Observed sales",
    future_name: str = "Forecast",
    caption: str | None = None,
) -> None:
    """Draw observed history and a separate future forecast.

    Unobserved months are breaks in the historical line. The future trace
    starts after the last historical month and is not joined to it.
    """
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.plotly_chart(
            _forecast_figure(
                history_periods,
                history_sales,
                future_periods,
                future_sales,
                value_name=value_name,
                history_name=history_name,
                future_name=future_name,
            ),
            width="stretch",
            key=chart_key or title,
        )
        st.caption(
            caption
            or (
                "The solid line is observed monthly sales. The dashed line is the future forecast. "
                "Filled months are breaks in the historical line and are not observed sales. "
                "This forecast has no prediction interval."
            )
        )


def render_series_chart(series: ChartSeries) -> None:
    """Render one interactive chart inside a white card."""
    with st.container(border=True):
        st.markdown(f"**{series.title}**")
        st.plotly_chart(_figure(series), width="stretch", key=series.title)
        if series.note:
            st.caption(series.note)


def _forecast_figure(
    history_periods: tuple[str, ...],
    history_sales: tuple[float | None, ...],
    future_periods: tuple[str, ...],
    future_sales: tuple[float, ...],
    *,
    value_name: str = "Sales",
    history_name: str = "Observed sales",
    future_name: str = "Forecast",
) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=list(history_periods),
            y=list(history_sales),
            name=history_name,
            mode="lines+markers",
            connectgaps=False,
            line={"color": "#1F6FEB", "width": 2},
            marker={"color": "#1F6FEB", "size": 7},
            hovertemplate=f"Month: %{{x}}<br>{history_name}: %{{y:,.2f}}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=list(future_periods),
            y=list(future_sales),
            name=future_name,
            mode="lines+markers",
            line={"color": "#0B1F3A", "width": 2, "dash": "dash"},
            marker={"color": "#0B1F3A", "size": 7, "symbol": "diamond"},
            hovertemplate=f"Month: %{{x}}<br>{future_name}: %{{y:,.2f}}<extra></extra>",
        )
    )
    if future_periods:
        figure.add_vline(x=future_periods[0], line_width=1, line_dash="dot", line_color="#8AA0B8")
        figure.add_annotation(
            x=future_periods[0],
            y=1,
            yref="paper",
            text="Forecast start",
            showarrow=False,
            yshift=12,
            font={"color": "#0B1F3A", "size": 12},
        )
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#122033", "family": "Segoe UI, sans-serif"},
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        height=340,
        legend={"orientation": "h", "y": 1.12},
    )
    figure.update_xaxes(title_text="Month", type="category", showgrid=False)
    figure.update_yaxes(title_text=value_name, gridcolor="#E3E8EF", zerolinecolor="#E3E8EF")
    return figure


def _figure(series: ChartSeries) -> go.Figure:
    hover = series.hover or tuple("" for _ in series.x)
    value = "%{y:.1%}" if series.y_format == "percent" else "%{y:,.2f}"
    if series.kind == "line":
        trace = go.Scatter(
            x=list(series.x),
            y=list(series.y),
            mode="lines+markers",
            line={"color": series.color, "width": 2},
            marker={"color": series.color, "size": 7},
            customdata=list(hover),
            hovertemplate="Period: %{x}<br>" + series.y_title + ": " + value + "<br>%{customdata}<extra></extra>",
        )
    elif series.kind == "column":
        trace = go.Bar(
            x=list(series.x),
            y=list(series.y),
            marker={"color": series.color},
            customdata=list(hover),
            hovertemplate="%{x}<br>" + series.y_title + ": " + value + "<br>%{customdata}<extra></extra>",
        )
    else:
        trace = go.Bar(
            x=list(series.y),
            y=list(series.x),
            orientation="h",
            marker={"color": series.color},
            hovertemplate="%{y}<br>" + series.y_title + ": %{x:,.2f}<extra></extra>",
        )
    figure = go.Figure(trace)
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#122033", "family": "Segoe UI, sans-serif"},
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        height=340,
        showlegend=False,
    )
    if series.kind == "column":
        figure.update_xaxes(title_text=series.x_title, type="category", showgrid=False)
        figure.update_yaxes(
            title_text=series.y_title,
            gridcolor="#E3E8EF",
            zerolinecolor="#E3E8EF",
            tickformat=".1%" if series.y_format == "percent" else None,
        )
    elif series.kind == "line":
        figure.update_xaxes(title_text=series.x_title, type="category", showgrid=False)
        figure.update_yaxes(
            title_text=series.y_title,
            gridcolor="#E3E8EF",
            zerolinecolor="#E3E8EF",
            tickformat=".1%" if series.y_format == "percent" else None,
        )
    else:
        figure.update_xaxes(title_text=series.y_title, gridcolor="#E3E8EF", zerolinecolor="#E3E8EF")
        figure.update_yaxes(title_text=series.x_title, automargin=True, showgrid=False)
    return figure
