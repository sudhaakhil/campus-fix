"""CampusFix ML - entry point.

Run with:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="CampusFix ML",
    page_icon=":material/build:",
    layout="wide",
    initial_sidebar_state="auto",
)

from campusfix.ui.state import get_model, get_settings, get_storage_cached  # noqa: E402
from campusfix.ui.theme import apply_theme  # noqa: E402

apply_theme()

# Load shared resources once; pages read them from the cache.
model, model_error = get_model()
get_storage_cached()

pages = {
    "Students": [
        st.Page("app_pages/home.py", title="Overview", icon=":material/home:", default=True),
        st.Page("app_pages/student.py", title="Report or track an issue", icon=":material/edit_note:"),
    ],
    "Maintenance office": [
        st.Page("app_pages/admin.py", title="Admin console (demo)", icon=":material/admin_panel_settings:"),
        st.Page("app_pages/analytics.py", title="Analytics", icon=":material/monitoring:"),
    ],
    "Machine learning": [
        st.Page("app_pages/ml_lab.py", title="ML Intelligence Lab", icon=":material/science:"),
    ],
}

with st.sidebar:
    st.markdown("### CampusFix ML")
    st.caption("Campus maintenance complaint detection and resolution")

nav = st.navigation(pages)

with st.sidebar:
    st.divider()
    if model is not None:
        st.caption(f"Model: `{model.info.name.split('/')[-1]}` · {model.info.dimension}-d · loaded in "
                   f"{model.info.load_seconds:.1f}s")
    else:
        st.caption("Model: not loaded (matching disabled)")
    st.caption(f"Storage: {get_settings().storage_backend.upper()}")

nav.run()
