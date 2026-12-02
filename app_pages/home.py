import streamlit as st

from campusfix.services.analytics import compute_kpis
from campusfix.ui.components import hero, kpi
from campusfix.ui.state import get_model, get_storage_cached

hero(
    "Campus maintenance, de-duplicated",
    "CampusFix ML",
    "Report a broken fan, a leaking tap or flaky Wi-Fi once. A sentence-embedding model finds reports that "
    "describe the same problem in the same building, so the maintenance office sees one issue with many "
    "affected students instead of twenty scattered tickets.",
)

storage = get_storage_cached()
df = storage.complaints_df()
k = compute_kpis(df, storage.relationships_df())

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi("Complaints", str(k.total), "All stored records", "accent")
with c2:
    kpi("Open", str(k.open), "Submitted to In Progress")
with c3:
    kpi("Resolved", str(k.resolved), "Resolved or closed")
with c4:
    kpi("Duplicate groups", str(k.duplicate_groups), "Confirmed by an admin", "warn")

if not df.empty and df["is_demo"].eq(1).any():
    st.caption("Includes DEMO DATA: synthetic complaints generated for this project, not real campus reports.")

st.write("")
left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("#### For students")
        st.markdown(
            "- Describe the issue and where it is.\n"
            "- Before you submit, see existing reports that look similar, with their real similarity scores.\n"
            "- Join an existing report (*this affects me too*), submit a new one, or ask an admin to check.\n"
            "- Track progress with your complaint ID and access code."
        )
        st.page_link("app_pages/student.py", label="Report or track an issue", icon=":material/arrow_forward:")
with right:
    with st.container(border=True):
        st.markdown("#### How the matching works")
        st.markdown(
            "1. Title and description are encoded by `all-MiniLM-L6-v2` into a 384-number vector.\n"
            "2. Vectors are normalised to length 1, so cosine similarity is a dot product.\n"
            "3. Reports in the same building scoring at or above the threshold are suggested.\n"
            "4. A person always decides. Nothing is merged automatically."
        )
        st.page_link("app_pages/ml_lab.py", label="Open the ML Intelligence Lab", icon=":material/arrow_forward:")

model, err = get_model()
if model is None:
    st.warning(f"The embedding model is not loaded, so similarity matching is off. ({err})")
