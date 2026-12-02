"""Complaint status workflow (a small finite-state machine)."""

from __future__ import annotations

from campusfix.config import STATUSES

ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "Submitted": ("Under Review", "Assigned", "Closed"),
    "Under Review": ("Assigned", "Closed"),
    "Assigned": ("In Progress", "Under Review"),
    "In Progress": ("Resolved", "Assigned"),
    "Resolved": ("Closed", "In Progress"),  # In Progress = reopen if the fix did not hold
    "Closed": (),
}


class InvalidTransition(ValueError):
    pass


def allowed_next(status: str) -> tuple[str, ...]:
    if status not in ALLOWED_TRANSITIONS:
        raise InvalidTransition(f"Unknown status: {status!r}")
    return ALLOWED_TRANSITIONS[status]


def check_transition(
    current: str,
    new: str,
    *,
    has_staff: bool,
    resolution_note: str | None,
) -> None:
    """Raise InvalidTransition if moving current -> new is not allowed."""
    if new not in STATUSES:
        raise InvalidTransition(f"Unknown status: {new!r}")
    if new == current:
        raise InvalidTransition(f"Complaint is already {current}.")
    if new not in allowed_next(current):
        options = ", ".join(allowed_next(current)) or "none"
        raise InvalidTransition(f"Cannot move from {current} to {new}. Allowed: {options}.")
    if new in ("Assigned", "In Progress") and not has_staff:
        raise InvalidTransition("Assign a staff member before moving to Assigned or In Progress.")
    if new == "Resolved" and not (resolution_note or "").strip():
        raise InvalidTransition("Add a resolution note before marking the complaint Resolved.")
