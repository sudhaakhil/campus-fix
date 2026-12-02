"""Reusable presentational helpers. All user text is HTML-escaped before rendering."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from campusfix.services.matching import LOCATION_LABELS, Match
from campusfix.ui.theme import STATUS_COLORS


def floor_label(floor: str) -> str:
    """'2' -> 'Floor 2', 'Ground' -> 'Ground floor', 'Terrace' -> 'Terrace'."""
    f = (floor or "").strip()
    if not f:
        return ""
    if f.isdigit():
        return f"Floor {f}"
    return f"{f} floor" if f.lower() in ("ground", "basement") else f


def hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="cf-hero"><div class="cf-eyebrow">{escape(eyebrow)}</div>'
        f"<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def demo_banner(text: str) -> None:
    st.markdown(f'<div class="cf-demo" role="note"><strong>DEMO MODE.</strong> {escape(text)}</div>',
                unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", tone: str = "", small: bool = False) -> None:
    cls = {"accent": " cf-accent", "warn": " cf-warn"}.get(tone, "")
    vcls = " cf-sm" if small else ""
    st.markdown(
        f'<div class="cf-kpi{cls}"><div class="cf-kpi-label" title="{escape(label)}">{escape(label)}</div>'
        f'<div class="cf-kpi-value{vcls}">{escape(value)}</div>'
        f'<div class="cf-kpi-sub">{escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def status_badge(status: str) -> str:
    color = STATUS_COLORS.get(status, "#64748B")
    return f'<span class="cf-badge" style="background:{color}">{escape(status)}</span>'


def location_chip(level: str) -> str:
    cls = "cf-loc-diff" if level == "different_building" else "cf-loc-same"
    return f'<span class="cf-chip {cls}">{escape(LOCATION_LABELS.get(level, level))}</span>'


def empty_state(title: str, body: str) -> None:
    st.markdown(f'<div class="cf-empty"><strong>{escape(title)}</strong>{escape(body)}</div>',
                unsafe_allow_html=True)


def score_html(score: float) -> str:
    pct = max(0.0, min(1.0, score)) * 100
    return (f'<span class="cf-score">{score:.3f}</span>'
            f'<div class="cf-scorebar" aria-hidden="true"><span style="width:{pct:.0f}%"></span></div>')


def match_card(m: Match, *, key_prefix: str) -> str | None:
    """Render one similar-complaint card. Returns the action the user clicked, if any."""
    c = m.candidate
    preview = c.description if len(c.description) <= 180 else c.description[:177].rstrip() + "..."
    with st.container(border=True):
        left, right = st.columns([4, 1])
        with left:
            st.markdown(
                f'<span class="cf-chip cf-code">{escape(c.public_id)}</span> {status_badge(c.status)} '
                f'{location_chip(m.location_level)}<br><strong>{escape(c.title)}</strong>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="cf-muted">{escape(preview)}</div>', unsafe_allow_html=True)
            loc = ", ".join(x for x in [c.building, floor_label(c.floor), c.room] if x)
            st.markdown(f'<div class="cf-muted">{escape(loc)}</div>', unsafe_allow_html=True)
        with right:
            st.markdown(f'<div class="cf-muted">Cosine similarity</div>{score_html(m.score)}', unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        action = None
        if b1.button("This affects me too", key=f"{key_prefix}-aff-{c.public_id}", use_container_width=True,
                     disabled=c.status in ("Resolved", "Closed"),
                     help="Adds you to this existing report instead of creating a new one."):
            action = "affects"
        if b2.button("Submit mine and request review", key=f"{key_prefix}-rev-{c.public_id}",
                     use_container_width=True,
                     help="Creates your complaint and asks an admin to check whether it duplicates this one."):
            action = "review"
        return action


def timeline(history: pd.DataFrame) -> None:
    if history.empty:
        empty_state("No updates yet", "Status changes and admin notes will appear here.")
        return
    items = []
    for _, h in history.iterrows():
        when = pd.to_datetime(h["created_at"]).strftime("%d %b %Y, %H:%M")
        if h["event_type"] == "status":
            head = f"Status: {escape(str(h['to_status']))}"
        elif h["event_type"] == "assignment":
            head = "Staff assigned"
        elif h["event_type"] == "duplicate_review":
            head = "Duplicate review"
        else:
            head = "Update from maintenance office"
        note = f"<div>{escape(str(h['note']))}</div>" if h["note"] else ""
        items.append(f'<div class="cf-tl-item"><div class="cf-tl-time">{when}</div><strong>{head}</strong>{note}</div>')
    st.markdown(f'<div class="cf-timeline">{"".join(items)}</div>', unsafe_allow_html=True)
