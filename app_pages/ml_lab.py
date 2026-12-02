import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from campusfix.config import DATA_DIR
from campusfix.services.evaluation import (
    best_threshold,
    compute_metrics,
    errors,
    load_pairs,
    score_pairs,
    threshold_sweep,
)
from campusfix.ui.components import hero, kpi
from campusfix.ui.state import current_threshold, get_model, model_unavailable_notice
from campusfix.ui.theme import AMBER, NAVY, TEAL

hero("Machine learning", "ML Intelligence Lab",
     "See exactly what the model computes: embeddings, cosine similarity, and how the threshold "
     "trades precision for recall on a separate hand-labelled test set.")

model, model_error = get_model()
if model is None:
    model_unavailable_notice(model_error)
    st.stop()

st.markdown(f"**Model:** `{model.info.name}` · output dimension **{model.info.dimension}** · "
            f"device **{model.info.device}** · loaded in **{model.info.load_seconds:.1f}s** "
            "(cached for the life of the server process with `st.cache_resource`).")
st.caption("The model is used as-is (not fine-tuned). It produces vectors only; it does not classify "
           "categories or predict urgency.")

EXAMPLES = {
    "Similar: paraphrase, few shared words": (
        "Water is dripping from the bathroom ceiling on the second floor.",
        "There's a leak from the roof of the 2nd floor washroom, puddles every morning.",
    ),
    "Unrelated: different problems": (
        "The projector in room 204 shows no display.",
        "Stray dogs chase students near the hostel gate at night.",
    ),
    "Tricky: same place, different problem": (
        "The ceiling fan in room 110 is not rotating.",
        "The tube light in room 110 keeps flickering.",
    ),
    "Tricky: same object, different fault": (
        "The water cooler near reception is leaking.",
        "The water cooler near reception does not cool the water.",
    ),
}

st.markdown("### 1. Compare two texts")
choice = st.selectbox("Load an example", list(EXAMPLES))
a_default, b_default = EXAMPLES[choice]
c1, c2 = st.columns(2)
text_a = c1.text_area("Text A", value=a_default, height=100, key=f"a-{choice}")
text_b = c2.text_area("Text B", value=b_default, height=100, key=f"b-{choice}")
threshold = st.slider("Decision threshold", 0.0, 1.0, current_threshold(), 0.01, key="lab_threshold")

if text_a.strip() and text_b.strip():
    va, vb = model.encode([text_a, text_b])
    products = va * vb
    score = float(products.sum())
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Cosine similarity", f"{score:.4f}", "= A · B (unit vectors)", "accent")
    with k2:
        verdict = "Likely same issue" if score >= threshold else "Likely different"
        kpi("Verdict at threshold", verdict, f"{score:.3f} {'≥' if score >= threshold else '<'} {threshold:.2f}",
            "accent" if score >= threshold else "warn", small=True)
    with k3:
        kpi("Vector lengths", f"{np.linalg.norm(va):.4f} · {np.linalg.norm(vb):.4f}", "‖A‖ and ‖B‖ (L2 norms)", small=True)
    with k4:
        kpi("Dimensions", str(va.shape[0]), "numbers per sentence")

    with st.expander("Look inside the embeddings", expanded=False):
        n = st.slider("Dimensions to plot", 16, int(va.shape[0]), 48, 16)
        dims = np.arange(n)
        fig = go.Figure()
        fig.add_bar(x=dims, y=va[:n], name="A", marker_color=TEAL)
        fig.add_bar(x=dims, y=vb[:n], name="B", marker_color=NAVY)
        fig.update_layout(barmode="group", height=280, margin=dict(l=10, r=10, t=30, b=10),
                          title=f"First {n} of {va.shape[0]} embedding values",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        top = np.argsort(-np.abs(products))[:10]
        st.markdown("Cosine similarity is the sum of the 384 element-wise products A[i]·B[i]. "
                    "The ten dimensions that contribute most (positive or negative):")
        st.dataframe(pd.DataFrame({"dimension": top, "A[i]": va[top], "B[i]": vb[top], "A[i]·B[i]": products[top]}),
                     hide_index=True, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["A[i]", "B[i]", "A[i]·B[i]"]})
        st.caption(f"Sum of all products = {products.sum():.6f}. Individual dimensions have no human-readable "
                   "meaning; only the overall direction of the vector does.")

# ------------------------------------------------------------- evaluation
st.markdown("### 2. Evaluation on hand-labelled pairs")


@st.cache_data(show_spinner="Scoring labelled pairs with the model...")
def scored_pairs(model_name: str) -> pd.DataFrame:
    return score_pairs(load_pairs(DATA_DIR / "labeled_pairs.csv"), get_model()[0])


df = scored_pairs(model.info.name)
dev, test = df[df["split"] == "dev"], df[df["split"] == "test"]
t_star = best_threshold(dev["label"], dev["score"])
m_test = compute_metrics(test["label"], test["score"], t_star)

st.markdown(
    f"`data/labeled_pairs.csv` holds **{len(df)}** text pairs written for this project and labelled by hand "
    f"(1 = same maintenance problem, 0 = different). They are **separate from the demo complaints**. "
    f"The threshold is chosen on the **dev** split ({len(dev)} pairs) by maximising F1, then measured once on the "
    f"**test** split ({len(test)} pairs)."
)
e1, e2, e3, e4 = st.columns(4)
with e1:
    kpi("Threshold", f"{t_star:.2f}", "Chosen on dev by max F1", "accent")
with e2:
    kpi("Test precision", f"{m_test.precision:.2f}", f"{m_test.tp} TP / {m_test.tp + m_test.fp} predicted")
with e3:
    kpi("Test recall", f"{m_test.recall:.2f}", f"{m_test.tp} TP / {m_test.tp + m_test.fn} actual")
with e4:
    kpi("Test F1", f"{m_test.f1:.2f}", f"accuracy {m_test.accuracy:.2f}")
st.caption(f"With only {len(test)} test pairs, one changed prediction moves these numbers by several points. "
           "They describe this small dataset, not real-world accuracy.")

left, right = st.columns(2)
with left:
    sweep = threshold_sweep(dev["label"], dev["score"]).melt("threshold", var_name="metric", value_name="value")
    fig = px.line(sweep, x="threshold", y="value", color="metric", title="Dev split: metrics vs threshold",
                  color_discrete_map={"precision": NAVY, "recall": AMBER, "f1": TEAL})
    fig.add_vline(x=t_star, line_dash="dash", line_color="#94A3B8")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)
with right:
    hist = test.assign(label=test["label"].map({1: "Same problem", 0: "Different problem"}))
    fig = px.histogram(hist, x="score", color="label", nbins=20, barmode="overlay", opacity=0.75,
                       title="Test split: score distribution by true label",
                       color_discrete_map={"Same problem": TEAL, "Different problem": AMBER})
    fig.add_vline(x=t_star, line_dash="dash", line_color="#94A3B8")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2, title=""))
    st.plotly_chart(fig, use_container_width=True)

cm = pd.DataFrame([[m_test.tp, m_test.fn], [m_test.fp, m_test.tn]],
                  index=["Actually same", "Actually different"], columns=["Predicted same", "Predicted different"])
st.markdown("**Test confusion matrix** at the dev-chosen threshold")
st.dataframe(cm, use_container_width=False)

fp, fn = errors(test, t_star)
st.markdown("#### Errors on the test split")
st.markdown(
    "- **False positive**: the model scores two *different* problems above the threshold. Typical cause: the "
    "texts share the same object or place (\"water cooler\", \"room 110\") so their vectors point the same way "
    "even though the fault differs. In the app the cost is low: an admin rejects the suggestion.\n"
    "- **False negative**: the same problem described with different vocabulary scores below the threshold. "
    "The cost is a duplicate ticket that slips through, which is why students can still request a review."
)
cols = ["pair_id", "kind", "score", "text_a", "text_b"]
fmt = {"score": st.column_config.NumberColumn(format="%.3f", width="small"),
       "pair_id": st.column_config.TextColumn("pair", width="small"),
       "kind": st.column_config.TextColumn(width="small"),
       "text_a": st.column_config.TextColumn(width="large"),
       "text_b": st.column_config.TextColumn(width="large")}
for title, rows in (("False positives", fp), ("False negatives", fn)):
    st.markdown(f"**{title} ({len(rows)})**")
    if rows.empty:
        st.caption("None at this threshold.")
    else:
        st.dataframe(rows[cols], hide_index=True, use_container_width=True, column_config=fmt)

with st.expander("Explore other thresholds on the test split"):
    st.warning("Choosing a threshold by looking at test results is tuning on test data. The numbers below are for "
               "exploration only; the honest estimate is the one above, chosen on dev.")
    t = st.slider("Threshold", 0.20, 0.95, float(t_star), 0.01, key="test_explore")
    m = compute_metrics(test["label"], test["score"], t)
    st.write(f"Precision **{m.precision:.2f}** · Recall **{m.recall:.2f}** · F1 **{m.f1:.2f}** "
             f"(TP {m.tp}, FP {m.fp}, TN {m.tn}, FN {m.fn})")

with st.expander("All scored pairs"):
    st.dataframe(df[["pair_id", "split", "label", "kind", "score", "text_a", "text_b"]], hide_index=True,
                 use_container_width=True, column_config=fmt)
