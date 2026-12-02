import plotly.express as px
import streamlit as st

from campusfix.config import STATUSES
from campusfix.services.analytics import (
    compute_kpis,
    counts_by,
    daily_trend,
    resolution_by_category,
)
from campusfix.ui.components import empty_state, hero, kpi
from campusfix.ui.state import get_storage_cached
from campusfix.ui.theme import CHART_SEQUENCE, NAVY, STATUS_COLORS, TEAL

storage = get_storage_cached()
df = storage.complaints_df()

hero("Analytics", "Maintenance analytics",
     "Every number on this page is computed from the records in the database at page load.")

if df.empty:
    empty_state("No data yet", "Charts appear once complaints are submitted.")
    st.stop()

if df["is_demo"].eq(1).any():
    st.caption(f"{int(df['is_demo'].sum())} of {len(df)} records are DEMO DATA (synthetic).")

k = compute_kpis(df, storage.relationships_df())
cols = st.columns(3) + st.columns(3)
cards = [
    ("Total complaints", str(k.total), "All stored records", "accent"),
    ("Open", str(k.open), "Submitted to In Progress", ""),
    ("Resolved", str(k.resolved), "Resolved or closed", ""),
    ("Duplicate groups", str(k.duplicate_groups), "Confirmed by an admin", "warn"),
    ("People affected", str(k.people_affected), "Distinct reporters and 'affects me too'", ""),
    ("Avg resolution",
     f"{k.avg_resolution_hours:.1f} h" if k.avg_resolution_hours is not None else "n/a",
     f"Across {k.resolved_with_time} resolved complaints" if k.resolved_with_time else "No resolved records yet", ""),
]
for col, (label, value, sub, tone) in zip(cols, cards):
    with col:
        kpi(label, value, sub, tone)


def style(fig, height=320):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color=NAVY), showlegend=False,
        title_font=dict(size=15),
    )
    fig.update_xaxes(gridcolor="#E8EFF5")
    fig.update_yaxes(gridcolor="#E8EFF5")
    return fig


st.write("")
a, b = st.columns(2)
with a:
    cat = counts_by(df, "category").sort_values("count")
    st.plotly_chart(style(px.bar(cat, x="count", y="category", orientation="h", title="Complaints by category",
                                 color_discrete_sequence=[TEAL], labels={"count": "Complaints", "category": ""})),
                    use_container_width=True)
with b:
    status = counts_by(df, "status")
    fig = px.bar(status, x="status", y="count", title="Complaints by status", color="status",
                 color_discrete_map=STATUS_COLORS, category_orders={"status": STATUSES},
                 labels={"count": "Complaints", "status": ""})
    st.plotly_chart(style(fig), use_container_width=True)

c, d = st.columns(2)
with c:
    bld = counts_by(df, "building").sort_values("count")
    st.plotly_chart(style(px.bar(bld, x="count", y="building", orientation="h", title="Complaints by building",
                                 color_discrete_sequence=[NAVY], labels={"count": "Complaints", "building": ""})),
                    use_container_width=True)
with d:
    trend = daily_trend(df)
    fig = px.area(trend, x="date", y="count", title="New complaints per day",
                  color_discrete_sequence=[TEAL], labels={"count": "Complaints", "date": ""})
    st.plotly_chart(style(fig), use_container_width=True)

res = resolution_by_category(df)
if res.empty:
    empty_state("No resolution times yet", "Average resolution time appears once complaints are resolved.")
else:
    fig = px.bar(res, x="category", y="avg_hours", title="Average resolution time by category (hours)",
                 color_discrete_sequence=CHART_SEQUENCE[2:3], text=res["n"].map(lambda n: f"n={n}"),
                 labels={"avg_hours": "Hours", "category": ""})
    st.plotly_chart(style(fig, 340), use_container_width=True)
    st.caption("Resolution time = resolved_at − created_at. `n` is the number of resolved complaints behind each bar; "
               "small n means the average is not reliable.")
