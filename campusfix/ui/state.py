"""Cached, process-wide resources (model + storage) and shared helpers for pages."""

from __future__ import annotations

import numpy as np
import streamlit as st

from campusfix.config import Settings, load_settings
from campusfix.seed import seed_demo_data
from campusfix.services.db import Storage, get_storage
from campusfix.services.index import embed_candidates
from campusfix.services.matching import Candidate
from campusfix.services.ml import EmbeddingService, try_load_embedding_service


@st.cache_resource(show_spinner=False)
def get_settings() -> Settings:
    return load_settings()


@st.cache_resource(show_spinner="Loading the sentence-embedding model (first run downloads ~90 MB)...")
def _load_model(model_name: str) -> tuple[EmbeddingService | None, str | None]:
    # Loaded once per server process and shared by every session.
    return try_load_embedding_service(model_name)


def get_model() -> tuple[EmbeddingService | None, str | None]:
    return _load_model(get_settings().model_name)


@st.cache_resource(show_spinner="Preparing the database...")
def _storage(path_key: str) -> Storage:
    storage = get_storage(get_settings())
    if storage.complaints_df().empty:
        model, _ = get_model()
        seed_demo_data(storage, encoder=model)
    return storage


def get_storage_cached() -> Storage:
    s = get_settings()
    return _storage(f"{s.storage_backend}:{s.sqlite_path}")


def current_threshold() -> float:
    if "threshold" not in st.session_state:
        st.session_state["threshold"] = get_settings().similarity_threshold
    return float(st.session_state["threshold"])


def candidate_vectors(candidates: list[Candidate]) -> np.ndarray | None:
    model, _ = get_model()
    if model is None or not candidates:
        return None
    return embed_candidates(get_storage_cached(), model, model.info.name, candidates)


def model_unavailable_notice(error: str | None) -> None:
    st.error(
        "The similarity model could not be loaded, so matching is switched off. "
        "Complaints can still be submitted and managed.\n\n"
        f"Details: `{error}`\n\n"
        "Fix: connect to the internet once so the model can download from Hugging Face, "
        "or check that `sentence-transformers` and `torch` are installed in this environment."
    )
