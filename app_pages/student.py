import uuid
from html import escape
from datetime import datetime

import streamlit as st

from campusfix.config import BUILDINGS, CATEGORIES
from campusfix.services.db import NotFound, demo_access_code
from campusfix.services.matching import SCOPE_ANY, SCOPE_SAME_BUILDING, rank_matches
from campusfix.services.ml import complaint_text
from campusfix.services.validation import ComplaintInput, validate_complaint, validate_tracking
from campusfix.ui.components import empty_state, floor_label, hero, kpi, match_card, status_badge, timeline
from campusfix.ui.state import (
    candidate_vectors,
    current_threshold,
    get_model,
    get_settings,
    get_storage_cached,
    model_unavailable_notice,
)

storage = get_storage_cached()
model, model_error = get_model()
settings = get_settings()

hero(
    "Student portal",
    "Report or track a maintenance issue",
    "We check for similar existing reports before you submit, so one problem gets one ticket "
    "and every affected student is counted.",
)

report_tab, track_tab = st.tabs(["Report an issue", "Track a complaint"])


def _reset_report():
    for k in ("draft", "draft_token", "result", "matches_cache"):
        st.session_state.pop(k, None)


def _create(draft: ComplaintInput, review_of: tuple[str, float] | None = None) -> None:
    res = storage.create_complaint(draft, submission_token=st.session_state["draft_token"])
    if review_of and res.created:
        storage.request_review(res.public_id, review_of[0], review_of[1])
    st.session_state["result"] = {
        "kind": "review" if review_of else "new",
        "public_id": res.public_id,
        "access_code": res.access_code,
        "review_of": review_of[0] if review_of else None,
    }


# ------------------------------------------------------------------ report
with report_tab:
    result = st.session_state.get("result")
    if result:
        with st.container(border=True):
            if result["kind"] == "affects":
                st.success(f"You have been added to {result['public_id']}. Thank you, this helps the office "
                           "prioritise issues that affect many students.")
                try:
                    row = storage.get_complaint(result["public_id"])
                    st.markdown(f"Current status: {status_badge(row['status'])} &nbsp; People affected: "
                                f"**{storage.affected_count(result['public_id'])}**", unsafe_allow_html=True)
                except NotFound:
                    pass
                st.caption("Only the original reporter holds the access code for this complaint's full timeline.")
            else:
                msg = "Complaint submitted." if result["kind"] == "new" else (
                    f"Complaint submitted and flagged for an admin to compare with {result['review_of']}.")
                st.success(msg)
                if result["access_code"]:
                    c1, c2 = st.columns(2)
                    c1.metric("Complaint ID", result["public_id"])
                    c2.metric("Access code", result["access_code"])
                    st.warning("Save the access code now. It is stored only as a hash and cannot be shown again.")
                else:
                    st.info(f"This submission was already saved as {result['public_id']}.")
        st.button("Report another issue", on_click=_reset_report, type="primary")
    else:
        st.markdown("#### 1. Describe the issue")
        # Outside the form so the identity fields below switch immediately when toggled.
        anonymous = st.toggle("Report anonymously", key="anonymous",
                              help="Your name is not stored; an anonymous ID is used instead.")
        with st.form("complaint_form", border=True):
            reporter_name, anonymous_id = "", ""
            if anonymous:
                anonymous_id = st.text_input(
                    "Anonymous ID (optional)", max_chars=24, placeholder="e.g. ANON-7Q2K",
                    help="Reuse the same ID to group your reports. Leave blank to generate one.")
            else:
                reporter_name = st.text_input("Your name", max_chars=60)
            title = st.text_input("Title", max_chars=120, placeholder="e.g. Ceiling fan not working in room 110")
            description = st.text_area("Description", max_chars=1500, height=120,
                                       placeholder="What is wrong, since when, and how it affects you.")
            c1, c2 = st.columns(2)
            category = c1.selectbox("Category", CATEGORIES, index=None, placeholder="Choose a category")
            building = c2.selectbox("Building or hostel block", BUILDINGS, index=None, placeholder="Choose a building")
            c3, c4, c5, c6 = st.columns(4)
            floor = c3.text_input("Floor", max_chars=30, placeholder="Ground, 1, 2...")
            room = c4.text_input("Room / area", max_chars=30, placeholder="110, Corridor...")
            d = c5.date_input("Date noticed", value=datetime.now().date(), max_value=datetime.now().date())
            t = c6.time_input("Time noticed", value=datetime.now().time().replace(second=0, microsecond=0))
            checked = st.form_submit_button("Check for similar reports", type="primary")

        if checked:
            raw = ComplaintInput(
                reporter_name=reporter_name, anonymous=anonymous, anonymous_id=anonymous_id, title=title,
                description=description, category=category or "", building=building or "", floor=floor,
                room=room, incident_at=datetime.combine(d, t),
            )
            v = validate_complaint(raw)
            if not v.ok:
                st.error("Please fix the following:\n\n" + "\n".join(f"- {e}" for e in v.errors.values()))
            else:
                st.session_state["draft"] = v.cleaned
                st.session_state["draft_token"] = uuid.uuid4().hex
                st.session_state.pop("matches_cache", None)

        draft: ComplaintInput | None = st.session_state.get("draft")
        if draft:
            st.markdown("#### 2. Similar existing reports")
            threshold = current_threshold()
            s1, s2 = st.columns([2, 3])
            scope_label = s1.radio("Search in", ["Same building", "All buildings"], horizontal=True,
                                   help="The score never changes with location; this only filters the list.")
            scope = SCOPE_SAME_BUILDING if scope_label == "Same building" else SCOPE_ANY
            s2.markdown(f'<div class="cf-muted" style="padding-top:.6rem">Showing up to {settings.top_k} '
                        f"reports with cosine similarity ≥ {threshold:.2f} to your title and description.</div>",
                        unsafe_allow_html=True)

            matches = []
            if model is None:
                model_unavailable_notice(model_error)
            else:
                cands = storage.candidates()
                vecs = candidate_vectors(cands)
                q = model.encode([complaint_text(draft.title, draft.description)])[0]
                if vecs is not None:
                    matches = rank_matches(q, cands, vecs, building=draft.building, floor=draft.floor,
                                           room=draft.room, threshold=threshold, top_k=settings.top_k, scope=scope)

            if model is not None and not matches:
                empty_state("No similar reports found",
                            "Nothing above the similarity threshold" +
                            (" in this building." if scope == SCOPE_SAME_BUILDING else ".") +
                            " Your issue looks new - submit it below.")
            for m in matches:
                action = match_card(m, key_prefix="match")
                if action == "affects":
                    ident = storage.get_or_create_identity(anonymous=draft.anonymous, name=draft.reporter_name,
                                                           anonymous_id=draft.anonymous_id)
                    storage.add_affected(m.candidate.public_id, ident, m.score)
                    st.session_state["result"] = {"kind": "affects", "public_id": m.candidate.public_id}
                    st.rerun()
                elif action == "review":
                    _create(draft, review_of=(m.candidate.public_id, m.score))
                    st.rerun()

            st.markdown("#### 3. Submit")
            b1, b2 = st.columns([1, 3])
            if b1.button("Submit as a new complaint", type="primary", use_container_width=True):
                _create(draft)
                st.rerun()
            b2.button("Edit details", on_click=_reset_report)

# ------------------------------------------------------------------- track
with track_tab:
    with st.form("track_form", border=True):
        c1, c2 = st.columns(2)
        pid = c1.text_input("Complaint ID", placeholder="CF-1042")
        code = c2.text_input("Access code", placeholder="6 characters", type="password")
        go = st.form_submit_button("Track", type="primary")

    with st.expander("Trying the demo? Use a DEMO DATA complaint"):
        rows = []
        for key in ("D004", "D015", "D001"):
            p = storage.public_id_for_seed(key)
            if p:
                rows.append(f"- `{p}` with code `{demo_access_code(key)}`")
        st.markdown("\n".join(rows) if rows else "Demo data has not been loaded.")

    if go:
        errs = validate_tracking(pid, code)
        if errs:
            st.error(" ".join(errs.values()))
        elif not storage.verify_access(pid, code):
            st.error("No complaint matches that ID and access code.")
        else:
            st.session_state["tracking"] = pid.strip().upper()

    tracked = st.session_state.get("tracking")
    if tracked:
        row = storage.get_complaint(tracked)
        with st.container(border=True):
            st.markdown(f'<span class="cf-chip cf-code">{escape(row["public_id"])}</span> '
                        f'{status_badge(row["status"])}'
                        f'<h3 style="margin:.4rem 0">{escape(row["title"])}</h3>', unsafe_allow_html=True)
            st.text(row["description"])
            m1, m2 = st.columns(2)
            with m1:
                kpi("Category", row["category"], "", small=True)
            with m2:
                kpi("Location", row["building"], ", ".join(x for x in [floor_label(row["floor"]), row["room"]] if x),
                    small=True)
            m3, m4 = st.columns(2)
            with m3:
                kpi("Assigned team", row["staff_team"] or "Not yet assigned", row["staff_name"] or "", small=True)
            with m4:
                kpi("People affected", str(storage.affected_count(tracked)), "Reporter, joiners and linked duplicates",
                    small=True)
            if row["resolution_note"]:
                st.info(f"Resolution: {row['resolution_note']}")
        t1, t2 = st.columns([3, 2])
        with t1:
            st.markdown("#### Timeline")
            timeline(storage.history(tracked))
        with t2:
            st.markdown("#### Related reports")
            rel = storage.related(tracked)
            if rel.empty:
                empty_state("No linked reports", "Reports an admin confirms as the same issue appear here.")
            else:
                for r in rel.itertuples():
                    with st.container(border=True):
                        st.markdown(
                            f'<span class="cf-chip cf-code">{escape(r.public_id)}</span> {status_badge(r.status)}'
                            f'<br><strong>{escape(r.title)}</strong>'
                            f'<div class="cf-muted">{escape(r.link)} · {escape(r.building)} · '
                            f'similarity {r.score:.3f}</div>',
                            unsafe_allow_html=True)
        if st.button("Stop tracking"):
            st.session_state.pop("tracking", None)
            st.rerun()
