"""Static pins for the dashboard page bugs the browser tier found.

The behaviour is proven in a real browser by tests/e2e/test_e2e_dashboard.py
(opt-in: `make test-e2e`). These checks run in the normal suite so the fixes
cannot quietly regress where Playwright is not installed.
"""

from __future__ import annotations

from core import dashboard

PAGE = dashboard._PAGE


def test_the_stream_is_not_requested_before_the_token_is_attached():
    """A bare src="/stream" sent an unauthenticated request (a 401 and a console
    error) on every load of a token-protected device."""
    assert 'src="/stream"' not in PAGE
    assert '"/stream?token=" + encodeURIComponent(TOKEN)' in PAGE


def test_a_refused_token_is_reported_not_shown_as_an_outage():
    """401 used to fall into the generic catch and read "reconnecting…" forever."""
    assert "r.status === 401" in PAGE and "device token required" in PAGE


def test_the_token_is_taken_out_of_the_address_bar():
    assert "history.replaceState" in PAGE and 'searchParams.delete("token")' in PAGE
    assert "sessionStorage" in PAGE and "localStorage" not in PAGE  # per tab, never persisted


def test_a_refused_mode_switch_is_shown():
    """The 409 from POST /api/preset was discarded: a refused click did nothing visible."""
    assert 'id="modeMsg" role="status"' in PAGE
    assert "Not switched: " in PAGE


def test_mode_buttons_expose_their_state_and_stay_readable_in_dark_mode():
    assert "aria-pressed=" in PAGE
    # A <button> does not inherit colour: black on the dark background.
    assert "button.chip { color:inherit;" in PAGE
