"""Chart containers.

``render_chart_slot`` reserves a card for a later page. ``render_series_chart``
draws one Plotly chart from values the analytics engines already calculated.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.design import ACCENT, GRID, INK, LOSS, NAVY
from dashboard.overview_data import ChartSeries


def render_chart_slot(title: str, note: str) -> None:
    """Render an empty chart card."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(note)


def render_series_chart(series: ChartSeries) -> None:
    """Render one interactive chart inside a white card."""
    with st.container(border=True):
        st.markdown(f"**{series.title}**")
        st.plotly_chart(_figure(series), width="stretch", key=series.title)
        if series.note:
            st.caption(series.note)


def _figure(series: ChartSeries) -> go.Figure:
    if series.y_secondary:
        return _grouped_bar(series)
    hover = series.hover or tuple("" for _ in series.x)
    value = _hover_token(series.y_format, "y")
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
        value = _hover_token(series.y_format, "x")
        trace = go.Bar(
            x=list(series.y),
            y=[_short_label(label) for label in series.x],
            orientation="h",
            marker={"color": series.color},
            customdata=list(series.x),
            hovertemplate="%{customdata}<br>" + series.y_title + ": " + value + "<extra></extra>",
        )
    figure = go.Figure(trace)
    figure.update_layout(**_layout(height=_chart_height(series), showlegend=False))
    _apply_axes(figure, series)
    return figure


def _grouped_bar(series: ChartSeries) -> go.Figure:
    labels = [_short_label(label) for label in series.x]
    profit_name = series.secondary_name or "Profit"
    profit_colours = [LOSS if value < 0 else NAVY for value in series.y_secondary]
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            name=series.y_title,
            y=labels,
            x=list(series.y),
            orientation="h",
            marker={"color": ACCENT},
            customdata=list(series.x),
            hovertemplate="%{customdata}<br>" + series.y_title + ": " + _hover_token("currency", "x") + "<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            name=profit_name,
            y=labels,
            x=list(series.y_secondary),
            orientation="h",
            marker={"color": profit_colours},
            customdata=list(series.x),
            hovertemplate="%{customdata}<br>" + profit_name + ": " + _hover_token("currency", "x") + "<extra></extra>",
        )
    )
    figure.update_layout(
        **_layout(height=max(320, 56 * len(labels) + 96), showlegend=True),
        barmode="group",
        legend={"orientation": "h", "y": 1.14},
    )
    figure.update_xaxes(
        title_text="Amount",
        gridcolor=GRID,
        zerolinecolor=GRID,
        tickformat="$,.0f",
        rangemode="tozero",
    )
    figure.update_yaxes(automargin=True, showgrid=False)
    return figure


def _layout(*, height: int, showlegend: bool) -> dict[str, object]:
    return {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": INK, "family": "Segoe UI, sans-serif"},
        "margin": {"l": 8, "r": 8, "t": 28 if showlegend else 8, "b": 8},
        "height": height,
        "showlegend": showlegend,
    }


def _apply_axes(figure: go.Figure, series: ChartSeries) -> None:
    tickformat = _tickformat(series.y_format)
    if series.kind == "bar":
        figure.update_xaxes(
            title_text=series.y_title,
            gridcolor=GRID,
            zerolinecolor=GRID,
            tickformat=tickformat,
            rangemode="tozero",
        )
        figure.update_yaxes(title_text="", automargin=True, showgrid=False)
        return
    figure.update_xaxes(title_text=series.x_title, type="category", showgrid=False)
    if series.kind == "line" and len(series.x) > 12:
        step = max(1, round(len(series.x) / 8))
        figure.update_xaxes(tickvals=list(series.x[::step]))
    figure.update_yaxes(
        title_text=series.y_title,
        gridcolor=GRID,
        zerolinecolor=GRID,
        tickformat=tickformat,
        rangemode="tozero",
    )


def _chart_height(series: ChartSeries) -> int:
    if series.kind != "bar":
        return 340
    return min(560, max(280, 36 * len(series.x) + 80))


def _tickformat(y_format: str) -> str | None:
    if y_format == "percent":
        return ".1%"
    if y_format == "currency":
        return "$,.0f"
    return None


def _hover_token(y_format: str, placeholder: str) -> str:
    if y_format == "percent":
        return f"%{{{placeholder}:.1%}}"
    if y_format == "currency":
        return f"$%{{{placeholder}:,.2f}}"
    return f"%{{{placeholder}:,.2f}}"


def _short_label(label: str) -> str:
    if len(label) <= 42:
        return label
    return label[:39].rstrip() + "..."
