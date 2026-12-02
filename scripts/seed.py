"""Load DEMO DATA into the configured database. Safe to run more than once.

    python -m scripts.seed            # uses the real model for duplicate scores
    python -m scripts.seed --no-model # skips the demo duplicate confirmations
"""

import argparse

from campusfix.config import load_settings
from campusfix.seed import seed_demo_data
from campusfix.services.db import get_storage
from campusfix.services.ml import try_load_embedding_service


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-model", action="store_true")
    args = parser.parse_args()
    settings = load_settings()
    storage = get_storage(settings)
    encoder = None
    if not args.no_model:
        encoder, err = try_load_embedding_service(settings.model_name)
        if encoder is None:
            print(f"Model unavailable ({err}); continuing without it.")
    report = seed_demo_data(storage, encoder=encoder)
    print(f"Database: {settings.sqlite_path}")
    print(f"Inserted {report.inserted}, already present {report.skipped}, "
          f"demo duplicates confirmed {report.duplicates_confirmed}. {report.note}")


if __name__ == "__main__":
    main()
