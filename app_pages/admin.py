from html import escape

import pandas as pd
import streamlit as st

from campusfix.config import BUILDINGS, CATEGORIES, OPEN_STATUSES, STATUSES
from campusfix.services.analytics import compute_kpis, filter_complaints, to_csv_bytes
from campusfix.services.db import NotFound
from campusfix.services.matching import find_duplicate_pairs, group_pairs
from campusfix.services.workflow import InvalidTransition, allowed_next
from campusfix.ui.components import demo_banner, empty_state, floor_label, hero, kpi, status_badge, timeline
from campusfix.ui.state import (
    candidate_vectors,
    current_threshold,
    get_model,
    get_storage_cached,
    model_unavailable_notice,
)

ACTOR = "admin (demo)"
storage = get_storage_cached()
model, model_error = get_model()

hero("Maintenance office", "Admin console",
     "Review potential duplicates, assign staff, update statuses and export records.")
demo_banner("This role switch is not authentication. Anyone with the link can open this page. "
            "Real deployments need proper login before admin features are exposed.")

df = storage.complaints_df()
k = compute_kpis(df, storage.relationships_df())
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi("Open", str(k.open), "Needs action", "accent")
with c2:
    unassigned = int(df["status"].isin(["Submitted", "Under Review"]).sum()) if not df.empty else 0
    kpi("Unassigned", str(unassigned), "Submitted or Under Review")
with c3:
    pending = storage.reviews_df()
    pending_n = int((pending["decision"] == "pending").sum()) if not pending.empty else 0
    kpi("Review requests", str(pending_n), "Awaiting a decision", "warn")
with c4:
    kpi("People affected", str(k.people_affected), "Incl. 'affects me too'")

overview, dups, manage = st.tabs(["Complaints", "Potential duplicates", "Update a complaint"])

# ---------------------------------------------------------------- overview
with overview:
    f1, f2, f3 = st.columns([2.6, 1, 1])
    statuses = f1.multiselect("Status", STATUSES, default=OPEN_STATUSES)
    cats = f2.multiselect("Category", CATEGORIES)
    blds = f3.multiselect("Building", BUILDINGS)
    search = st.text_input("Search ID, title or description", placeholder="Plain text search, e.g. CF-1004 or projector")
    view = filter_complaints(df, statuses=statuses, categories=cats, buildings=blds, search=search)
    st.caption(f"{len(view)} of {len(df)} complaints")
    if view.empty:
        empty_state("No complaints match these filters", "Clear a filter or search term to see more.")
    else:
        table = view.assign(
            location=view["building"] + " · " + view["floor"].map(floor_label)
            + view["room"].map(lambda r: f" · {r}" if r else ""),
            created=pd.to_datetime(view["created_at"]),
            assigned_to=view["assigned_to"].fillna("—"),
            duplicate_of=view["duplicate_of"].fillna(""),
        )
        st.dataframe(
            table[["public_id", "status", "title", "category", "location", "assigned_to", "also_affected",
                   "duplicate_of", "created"]],
            hide_index=True, use_container_width=True, height=420,
            column_config={
                "public_id": st.column_config.TextColumn("ID", width="small"),
                "status": st.column_config.TextColumn("Status", width=105),
                "title": st.column_config.TextColumn("Title", width="medium"),
                "category": "Category",
                "location": st.column_config.TextColumn("Location", width="medium"),
                "assigned_to": "Assigned to",
                "also_affected": st.column_config.NumberColumn("Also affected", width="small"),
                "duplicate_of": st.column_config.TextColumn("Duplicate of", width="small"),
                "created": st.column_config.DatetimeColumn("Created", format="D MMM, HH:mm"),
            },
        )
    st.download_button("Export filtered complaints to CSV", data=to_csv_bytes(view) if not view.empty else b"",
                       file_name="campusfix_complaints.csv", mime="text/csv", disabled=view.empty)

# -------------------------------------------------------------- duplicates
with dups:
    threshold = st.slider("Similarity threshold", 0.30, 0.95, current_threshold(), 0.01,
                          help="Cosine similarity cut-off. Shared with the student page for this session.")
    st.session_state["threshold"] = threshold
    include_closed = st.toggle("Include resolved and closed complaints", value=False)

    reviews = storage.reviews_df()
    pending_reviews = reviews[reviews["decision"] == "pending"] if not reviews.empty else reviews
    st.markdown("#### Student review requests")
    if pending_reviews.empty:
        empty_state("No pending requests", "When a student asks for a duplicate check it appears here.")
    for i, r in pending_reviews.iterrows():
        with st.container(border=True):
            st.markdown(f"**{r['complaint']}** {r['complaint_title']} &nbsp;vs&nbsp; **{r['candidate']}** "
                        f"{r['candidate_title']}  \nSimilarity at submission: `{r['score']:.3f}` · "
                        f"{r['complaint_building']} / {r['candidate_building']}")
            note = st.text_input("Reviewer note (optional)", key=f"rn-{i}")
            a, b = st.columns(2)
            if a.button(f"Confirm {r['complaint']} duplicates {r['candidate']}", key=f"ra-{i}", type="primary"):
                storage.decide_review(r["complaint"], r["candidate"], approve=True, score=r["score"],
                                      reviewer=ACTOR, note=note, source="student_request")
                st.rerun()
            if b.button("Not a duplicate", key=f"rr-{i}"):
                storage.decide_review(r["complaint"], r["candidate"], approve=False, score=r["score"],
                                      reviewer=ACTOR, note=note, source="student_request")
                st.rerun()

    st.markdown("#### Suggested groups (same building, score ≥ threshold)")
    if model is None:
        model_unavailable_notice(model_error)
    else:
        cands = storage.candidates(None if include_closed else OPEN_STATUSES)
        vecs = candidate_vectors(cands)
        pairs = []
        if vecs is not None and len(cands) > 1:
            # Pairs already decided by a human, or already linked, are not suggested again.
            linked = [(a, b) for a, b in zip(df["public_id"], df["duplicate_of"])
                      if isinstance(b, str) and b]  # empty cells are NaN floats
            pairs = find_duplicate_pairs(cands, vecs, threshold=threshold,
                                         skip_pairs=storage.decided_pairs() + linked)
        groups = group_pairs(pairs)
        if not groups:
            empty_state("No potential duplicates", "No undecided pair in the same building reaches this threshold.")
        for gi, g in enumerate(groups):
            with st.expander(f"Group {gi + 1}: {len(g.members)} reports · {g.members[0].building} · "
                             f"max similarity {g.max_score:.3f}", expanded=gi < 3):
                for m in g.members:
                    st.markdown(f"{status_badge(m.status)} <strong>{escape(m.public_id)}</strong> {escape(m.title)} "
                                f'<span class="cf-muted">· {escape(floor_label(m.floor))}{" · " + escape(m.room) if m.room else ""}</span>',
                                unsafe_allow_html=True)
                st.markdown("**Pairs to decide** (the newer report is linked to the older one)")
                for p in g.pairs:
                    older, newer = sorted([p.a, p.b], key=lambda c: int(c.public_id.split("-")[1]))
                    cols = st.columns([3, 1, 1])
                    cols[0].markdown(f"`{newer.public_id}` → `{older.public_id}` · similarity **{p.score:.3f}**")
                    if cols[1].button("Approve", key=f"ap-{newer.public_id}-{older.public_id}", type="primary"):
                        storage.decide_review(newer.public_id, older.public_id, approve=True, score=p.score,
                                              reviewer=ACTOR)
                        st.rerun()
                    if cols[2].button("Reject", key=f"rj-{newer.public_id}-{older.public_id}"):
                        storage.decide_review(newer.public_id, older.public_id, approve=False, score=p.score,
                                              reviewer=ACTOR)
                        st.rerun()

    with st.expander("Decision log"):
        decided = reviews[reviews["decision"] != "pending"] if not reviews.empty else reviews
        if decided.empty:
            st.caption("No decisions yet.")
        else:
            st.dataframe(decided[["complaint", "candidate", "score", "decision", "reviewer", "source", "note",
                                  "decided_at"]], hide_index=True, use_container_width=True,
                         column_config={"score": st.column_config.NumberColumn("Similarity", format="%.3f")})

# ------------------------------------------------------------------ manage
with manage:
    if df.empty:
        empty_state("No complaints yet", "Complaints submitted by students will appear here.")
    else:
        options = df.sort_values("public_id", key=lambda s: s.str[3:].astype(int), ascending=False)
        labels = {r.public_id: f"{r.public_id} · {r.status} · {r.title[:60]}" for r in options.itertuples()}
        pid = st.selectbox("Complaint", list(labels), format_func=labels.get)
        try:
            row = storage.get_complaint(pid)
        except NotFound:
            st.stop()
        left, right = st.columns([3, 2])
        with left:
            with st.container(border=True):
                st.markdown(f"{status_badge(row['status'])} &nbsp; <strong>{escape(row['title'])}</strong>", unsafe_allow_html=True)
                st.write(row["description"])
                st.caption(f"{row['category']} · {row['building']} · {floor_label(row['floor'])} · {row['room'] or '-'} · "
                           f"reported by {row['reporter']} · affected: {storage.affected_count(pid)}")
                if row["staff_name"]:
                    st.caption(f"Assigned to {row['staff_name']} ({row['staff_team']})")

            staff = storage.staff()
            with st.form("assign"):
                st.markdown("**Assign staff**")
                staff_labels = {int(r.id): f"{r.name} · {r.team}" for r in staff.itertuples()}
                sid = st.selectbox("Staff member", list(staff_labels), format_func=staff_labels.get)
                if st.form_submit_button("Assign", disabled=row["status"] in ("Resolved", "Closed")):
                    try:
                        storage.assign_staff(pid, sid, actor=ACTOR)
                        st.toast("Staff assigned")
                        st.rerun()
                    except InvalidTransition as e:
                        st.error(str(e))

            nxt = allowed_next(row["status"])
            with st.form("status"):
                st.markdown("**Change status**")
                if not nxt:
                    st.caption("Closed complaints cannot change status.")
                new_status = st.selectbox("Next status", nxt, disabled=not nxt)
                res_note = st.text_area("Resolution note (required for Resolved)", value=row["resolution_note"] or "")
                note = st.text_input("Note for the timeline (optional)")
                if st.form_submit_button("Update status", type="primary", disabled=not nxt):
                    try:
                        storage.change_status(pid, new_status, actor=ACTOR, note=note, resolution_note=res_note)
                        st.toast(f"Status changed to {new_status}")
                        st.rerun()
                    except InvalidTransition as e:
                        st.error(str(e))

            with st.form("note", clear_on_submit=True):
                st.markdown("**Post an update to the student**")
                upd = st.text_input("Update", placeholder="e.g. Technician visiting tomorrow at 10 am")
                if st.form_submit_button("Post update"):
                    try:
                        storage.add_update(pid, upd, actor=ACTOR)
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
        with right:
            st.markdown("#### Audit trail")
            timeline(storage.history(pid))
