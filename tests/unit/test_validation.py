from datetime import datetime, timedelta

from campusfix.services.validation import clean_text, validate_complaint, validate_tracking
from tests.conftest import make_input

NOW = datetime(2026, 11, 2, 12, 0)


def test_valid_input_passes_and_is_cleaned():
    res = validate_complaint(make_input(title="  Fan   not working \x07 ", room=" 110 "), now=NOW)
    assert res.ok, res.errors
    assert res.cleaned.title == "Fan not working"
    assert res.cleaned.room == "110"


def test_short_title_and_description_rejected():
    res = validate_complaint(make_input(title="Fan", description="broken"), now=NOW)
    assert set(res.errors) == {"title", "description"}


def test_named_requires_name_but_anonymous_does_not():
    assert "reporter_name" in validate_complaint(make_input(reporter_name=" "), now=NOW).errors
    res = validate_complaint(make_input(reporter_name="", anonymous=True, anonymous_id=""), now=NOW)
    assert res.ok
    assert res.cleaned.reporter_name == ""


def test_bad_anonymous_id_rejected():
    res = validate_complaint(make_input(anonymous=True, anonymous_id="a b!"), now=NOW)
    assert "anonymous_id" in res.errors


def test_unknown_category_and_building_rejected():
    res = validate_complaint(make_input(category="Magic", building="Moon Base"), now=NOW)
    assert {"category", "building"} <= set(res.errors)


def test_future_and_very_old_dates_rejected():
    assert "incident_at" in validate_complaint(make_input(incident_at=NOW + timedelta(days=1)), now=NOW).errors
    assert "incident_at" in validate_complaint(make_input(incident_at=NOW - timedelta(days=200)), now=NOW).errors


def test_missing_floor_rejected():
    assert "floor" in validate_complaint(make_input(floor=""), now=NOW).errors


def test_tracking_format():
    assert validate_tracking("CF-1001", "a1b2c3") == {}
    errs = validate_tracking("1001", "xyz")
    assert set(errs) == {"public_id", "access_code"}


def test_clean_text_strips_control_chars():
    assert clean_text("a\x00b\n\tc") == "ab c"
