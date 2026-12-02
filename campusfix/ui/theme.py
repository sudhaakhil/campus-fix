"""Scoped CSS for the CampusFix look. Every selector is prefixed with `.cf-`
or targets a specific Streamlit container so the default widgets keep working."""

import streamlit as st

NAVY = "#101C2D"
CANVAS = "#F7F9FC"
TEAL = "#0D9488"
SLATE = "#E8EFF5"
AMBER = "#F3A54B"
MUTED = "#5B6B80"

STATUS_COLORS = {
    "Submitted": "#64748B",
    "Under Review": "#B7791F",
    "Assigned": "#2563EB",
    "In Progress": "#7C3AED",
    "Resolved": "#0D9488",
    "Closed": "#334155",
}

CHART_SEQUENCE = [TEAL, NAVY, AMBER, "#3B82F6", "#8B5CF6", "#64748B", "#14B8A6", "#F59E0B", "#1E3A5F"]

CSS = f"""
<style>
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }}
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E8EFF5; }}
section[data-testid="stSidebar"] code {{ background: rgba(255,255,255,0.12); color: #FFFFFF; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"],
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{ background: rgba(13,148,136,0.25); }}

.cf-hero {{ background: linear-gradient(135deg, {NAVY} 0%, #1B2E47 100%); color: #fff;
  border-radius: 16px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem; }}
.cf-hero h1 {{ color: #fff; font-size: 1.7rem; margin: 0 0 .3rem 0; font-weight: 700; letter-spacing: -0.01em; }}
.cf-hero p {{ color: #C9D6E3; margin: 0; font-size: .98rem; max-width: 760px; }}
.cf-eyebrow {{ text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; color: {AMBER};
  font-weight: 700; margin-bottom: .35rem; }}

.cf-kpi {{ background: #fff; border: 1px solid {SLATE}; border-radius: 14px; padding: 1rem 1.1rem;
  box-shadow: 0 1px 2px rgba(16,28,45,0.04); min-height: 116px; margin-bottom: .75rem; }}
.cf-kpi .cf-kpi-label {{ color: {MUTED}; font-size: .78rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: .06em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.cf-kpi .cf-kpi-value {{ color: {NAVY}; font-size: 1.8rem; font-weight: 700; line-height: 1.2; margin-top: .2rem; }}
.cf-kpi .cf-kpi-value.cf-sm {{ font-size: 1.15rem; line-height: 1.35; margin-top: .45rem; }}
.cf-kpi .cf-kpi-sub {{ color: {MUTED}; font-size: .8rem; margin-top: .15rem; }}
.cf-kpi.cf-accent {{ border-top: 3px solid {TEAL}; }}
.cf-kpi.cf-warn {{ border-top: 3px solid {AMBER}; }}

.cf-badge {{ display: inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .75rem;
  font-weight: 600; color: #fff; white-space: nowrap; }}
.cf-chip {{ display: inline-block; padding: .1rem .5rem; border-radius: 6px; font-size: .75rem;
  background: {SLATE}; color: {NAVY}; margin-right: .3rem; white-space: nowrap; }}
.cf-chip.cf-loc-same {{ background: rgba(13,148,136,.14); color: #0B6F66; }}
.cf-chip.cf-loc-diff {{ background: rgba(243,165,75,.18); color: #8A5512; }}

.cf-score {{ font-variant-numeric: tabular-nums; font-weight: 700; color: {NAVY}; }}
.cf-scorebar {{ height: 6px; background: {SLATE}; border-radius: 4px; overflow: hidden; margin-top: .25rem; }}
.cf-scorebar > span {{ display: block; height: 100%; background: {TEAL}; }}

.cf-empty {{ border: 1px dashed #C5D3E0; border-radius: 14px; padding: 1.6rem; text-align: center;
  color: {MUTED}; background: #fff; }}
.cf-empty strong {{ color: {NAVY}; display: block; margin-bottom: .25rem; font-size: 1rem; }}

.cf-demo {{ background: rgba(243,165,75,.14); border: 1px solid rgba(243,165,75,.55); color: #6B4210;
  border-radius: 10px; padding: .55rem .8rem; font-size: .85rem; margin-bottom: 1rem; }}
.cf-muted {{ color: {MUTED}; font-size: .85rem; }}
.cf-code {{ font-family: ui-monospace, Consolas, monospace; background: {SLATE}; padding: .1rem .4rem;
  border-radius: 6px; }}

.cf-timeline {{ border-left: 2px solid {SLATE}; margin-left: .4rem; padding-left: 1rem; }}
.cf-timeline .cf-tl-item {{ position: relative; margin-bottom: .9rem; }}
.cf-timeline .cf-tl-item::before {{ content: ""; position: absolute; left: -1.38rem; top: .3rem; width: 10px;
  height: 10px; border-radius: 50%; background: {TEAL}; border: 2px solid #fff; box-shadow: 0 0 0 1px {TEAL}; }}
.cf-timeline .cf-tl-time {{ color: {MUTED}; font-size: .78rem; }}

@media (max-width: 640px) {{
  .cf-hero {{ padding: 1.1rem 1.1rem; }}
  .cf-hero h1 {{ font-size: 1.35rem; }}
  .cf-kpi .cf-kpi-value {{ font-size: 1.45rem; }}
}}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
