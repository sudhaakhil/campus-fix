"""Input validation for complaint submissions and tracking lookups."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from campusfix.config import BUILDINGS, CATEGORIES

TITLE_MIN, TITLE_MAX = 8, 120
DESC_MIN, DESC_MAX = 20, 1500
NAME_MAX = 60
ROOM_MAX = 30

PUBLIC_ID_RE = re.compile(r"^CF-\d{4,}$")
ACCESS_CODE_RE = re.compile(r"^[A-F0-9]{6}$")
ANON_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,24}$")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class ComplaintInput:
    reporter_name: str
    anonymous: bool
    anonymous_id: str
    title: str
    description: str
    category: str
    building: str
    floor: str
    room: str
    incident_at: datetime


@dataclass
class ValidationResult:
    errors: dict[str, str] = field(default_factory=dict)
    cleaned: ComplaintInput | None = None

    @property
    def ok(self) -> bool:
        return not self.errors


def clean_text(value: str | None) -> str:
    """Strip control characters and collapse runs of whitespace."""
    value = _CONTROL_CHARS.sub("", value or "")
    return re.sub(r"\s+", " ", value).strip()


def clean_multiline(value: str | None) -> str:
    value = _CONTROL_CHARS.sub("", value or "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in value.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def validate_complaint(data: ComplaintInput, now: datetime | None = None) -> ValidationResult:
    now = now or datetime.now()
    errors: dict[str, str] = {}

    name = clean_text(data.reporter_name)
    anon_id = clean_text(data.anonymous_id)
    if data.anonymous:
        if anon_id and not ANON_ID_RE.match(anon_id):
            errors["anonymous_id"] = "Anonymous ID must be 4-24 letters, digits, '-' or '_'."
        name = ""
    else:
        if len(name) < 2:
            errors["reporter_name"] = "Enter your name (at least 2 characters) or choose anonymous."
        elif len(name) > NAME_MAX:
            errors["reporter_name"] = f"Name must be at most {NAME_MAX} characters."

    title = clean_text(data.title)
    if len(title) < TITLE_MIN:
        errors["title"] = f"Title must be at least {TITLE_MIN} characters."
    elif len(title) > TITLE_MAX:
        errors["title"] = f"Title must be at most {TITLE_MAX} characters."

    description = clean_multiline(data.description)
    if len(description) < DESC_MIN:
        errors["description"] = f"Describe the problem in at least {DESC_MIN} characters."
    elif len(description) > DESC_MAX:
        errors["description"] = f"Description must be at most {DESC_MAX} characters."

    if data.category not in CATEGORIES:
        errors["category"] = "Choose a category from the list."
    if data.building not in BUILDINGS:
        errors["building"] = "Choose a building or hostel block from the list."

    floor = clean_text(data.floor)
    room = clean_text(data.room)
    if not floor:
        errors["floor"] = "Enter the floor (for example: Ground, 1, 2)."
    elif len(floor) > ROOM_MAX:
        errors["floor"] = f"Floor must be at most {ROOM_MAX} characters."
    if len(room) > ROOM_MAX:
        errors["room"] = f"Room must be at most {ROOM_MAX} characters."

    if data.incident_at > now + timedelta(minutes=5):
        errors["incident_at"] = "The date and time cannot be in the future."
    elif data.incident_at < now - timedelta(days=90):
        errors["incident_at"] = "Only issues from the last 90 days can be reported."

    if errors:
        return ValidationResult(errors=errors)
    return ValidationResult(
        cleaned=ComplaintInput(
            reporter_name=name,
            anonymous=data.anonymous,
            anonymous_id=anon_id,
            title=title,
            description=description,
            category=data.category,
            building=data.building,
            floor=floor,
            room=room,
            incident_at=data.incident_at.replace(second=0, microsecond=0),
        )
    )


def validate_tracking(public_id: str, access_code: str) -> dict[str, str]:
    errors: dict[str, str] = {}
    if not PUBLIC_ID_RE.match((public_id or "").strip().upper()):
        errors["public_id"] = "Complaint IDs look like CF-1042."
    if not ACCESS_CODE_RE.match((access_code or "").strip().upper()):
        errors["access_code"] = "Access codes are 6 characters (0-9, A-F)."
    return errors
