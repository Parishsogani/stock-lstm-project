"""Data preparation and Plotly rendering for the NIFTY 50 market heatmap."""
import math
from statistics import median

import pandas as pd
import plotly.graph_objects as go

from nifty50 import NIFTY50_STOCKS


_UNAVAILABLE_COLOR = "#8895A7"
_GAIN_COLORS = ("#4C9B72", "#0B6B42")
_LOSS_COLORS = ("#C75D63", "#A32430")


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mix_color(start, end, amount):
    start_rgb = tuple(int(start[index:index + 2], 16) for index in (1, 3, 5))
    end_rgb = tuple(int(end[index:index + 2], 16) for index in (1, 3, 5))
    channels = [
        round(left + (right - left) * amount)
        for left, right in zip(start_rgb, end_rgb)
    ]
    return "#{:02X}{:02X}{:02X}".format(*channels)


def _return_color(change):
    change = _number(change)
    if change is None:
        return _UNAVAILABLE_COLOR
    colors = _GAIN_COLORS if change >= 0 else _LOSS_COLORS
    strength = min(abs(change) / 5.0, 1.0)
    return _mix_color(colors[0], colors[1], strength)


def _format_money(value):
    return f"₹{value:,.2f}" if value is not None else "Unavailable"


def _format_market_cap(value):
    if value is None:
        return "Unavailable"
    if value >= 1_000_000_000_000:
        return f"₹{value / 1_000_000_000_000:.2f}T"
    if value >= 1_000_000_000:
        return f"₹{value / 1_000_000_000:.2f}B"
    return f"₹{value:,.0f}"


def build_heatmap_data(results, market_caps=None):
    """Return one heatmap row per maintained constituent, including missing data."""
    market_caps = market_caps or {}
    source_rows = {}
    if results is not None and not results.empty and "Ticker" in results:
        source_rows = (
            results.drop_duplicates("Ticker", keep="last")
            .set_index("Ticker")
            .to_dict(orient="index")
        )

    rows = []
    for company, ticker in NIFTY50_STOCKS:
        source = source_rows.get(ticker, {})
        is_ready = source.get("Status") == "Ready"
        change = _number(source.get("Daily change (%)")) if is_ready else None
        close = _number(source.get("Latest close (₹)")) if is_ready else None
        cap = _number(market_caps.get(ticker))
        sector = source.get("Sector")
        if not isinstance(sector, str) or not sector.strip():
            sector = "Other"
        price_date = source.get("Price date")
        if pd.isna(price_date) or not str(price_date).strip():
            price_date = "Unavailable"
        if cap is not None and cap <= 0:
            cap = None
        rows.append({
            "Company": company,
            "Ticker": ticker,
            "Symbol": ticker[:-3] if ticker.endswith(".NS") else ticker,
            "Sector": sector,
            "Daily change (%)": change,
            "Latest close (₹)": close,
            "Price date": str(price_date),
            "Market cap (₹)": cap,
        })

    available_caps = [row["Market cap (₹)"] for row in rows if row["Market cap (₹)"]]
    fallback_size = median(available_caps) if available_caps else 1.0
    for row in rows:
        row["Size"] = row["Market cap (₹)"] or fallback_size
    return pd.DataFrame(rows)


def build_heatmap_figure(data):
    """Create an interactive sector-nested treemap from prepared constituent data."""
    nodes = [{
        "label": "NIFTY 50",
        "parent": "",
        "size": float(data["Size"].sum()),
        "change": None,
        "text": "NIFTY 50",
        "company": "NIFTY 50",
        "close": None,
        "date": "—",
        "market_cap": None,
        "available": f"{int(data['Daily change (%)'].notna().sum())} of 50 stocks have price data",
    }]

    for sector, constituents in data.groupby("Sector", sort=True):
        sector_size = float(constituents["Size"].sum())
        valid = constituents.dropna(subset=["Daily change (%)"])
        sector_change = None
        if not valid.empty:
            sector_change = float(
                (valid["Daily change (%)"] * valid["Size"]).sum()
                / valid["Size"].sum()
            )
        nodes.append({
            "label": sector,
            "parent": "NIFTY 50",
            "size": sector_size,
            "change": sector_change,
            "text": sector,
            "company": sector,
            "close": None,
            "date": "—",
            "market_cap": None,
            "available": f"{len(valid)} of {len(constituents)} stocks have price data",
        })
        for row in constituents.sort_values("Ticker").to_dict(orient="records"):
            change = _number(row["Daily change (%)"])
            close = _number(row["Latest close (₹)"])
            market_cap = _number(row["Market cap (₹)"])
            change_text = f"{change:+.2f}%" if change is not None else "N/A"
            nodes.append({
                "label": row["Symbol"],
                "parent": sector,
                "size": float(row["Size"]),
                "change": change,
                "text": f"{row['Symbol']}<br>{change_text}",
                "company": row["Company"],
                "close": close,
                "date": row["Price date"],
                "market_cap": market_cap,
                "available": "Available" if change is not None else "Price unavailable",
            })

    labels = [node["label"] for node in nodes]
    customdata = [
        [
            node["company"],
            f"{node['change']:+.2f}%" if node["change"] is not None else "N/A",
            _format_money(node["close"]),
            node["date"],
            _format_market_cap(node["market_cap"]),
            node["available"],
        ]
        for node in nodes
    ]
    figure = go.Figure(go.Treemap(
        labels=labels,
        parents=[node["parent"] for node in nodes],
        values=[node["size"] for node in nodes],
        branchvalues="total",
        text=[node["text"] for node in nodes],
        texttemplate="%{text}",
        textfont=dict(color="white", size=13),
        customdata=customdata,
        marker=dict(
            colors=[_return_color(node["change"]) for node in nodes],
            line=dict(color="white", width=2),
            pad=dict(t=3, l=3, r=3, b=3),
        ),
        tiling=dict(packing="squarify"),
        pathbar=dict(visible=True, thickness=18),
        hovertemplate=(
            "<b>%{customdata[0]}</b> · %{label}<br>"
            "Daily change: %{customdata[1]}<br>"
            "Latest close: %{customdata[2]}<br>"
            "Price date: %{customdata[3]}<br>"
            "Market cap: %{customdata[4]}<br>"
            "%{customdata[5]}<extra></extra>"
        ),
    ))
    figure.update_layout(
        height=690,
        margin=dict(l=4, r=4, t=8, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        uniformtext=dict(minsize=9, mode="hide"),
    )
    return figure
