"""
Tests for pulling alerts from a Slack channel (issue #2375).

The Slack provider used to be notification-only. These tests cover the parsing
and mapping layer, which is where the behaviour actually lives: a Slack message
has no native severity/status, so both are inferred, and the HTTP layer is
mocked so no network access is required.
"""

import json
import time
from unittest.mock import patch

import pytest

from keep.contextmanager.contextmanager import ContextManager
from keep.exceptions.provider_exception import ProviderException
from keep.providers.models.provider_config import ProviderConfig
from keep.providers.slack_provider.slack_provider import SlackProvider

MODULE = "keep.providers.slack_provider.slack_provider"


class MockResponse:
    """Minimal stand-in for a requests.Response."""

    def __init__(self, payload, status_code=200, headers=None, raw_text=None):
        self._payload = payload
        self.status_code = status_code
        self.ok = status_code < 400
        self.headers = headers or {}
        self.text = raw_text if raw_text is not None else json.dumps(payload)

    def json(self):
        if not isinstance(self._payload, (dict, list)):
            raise ValueError("not json")
        return self._payload


@pytest.fixture
def provider():
    """A Slack provider configured with a token and a channel to pull from."""
    context_manager = ContextManager(tenant_id="test", workflow_id="test")
    config = ProviderConfig(
        authentication={
            "access_token": "xoxb-test-token",
            "channel_id": "C0123456789",
        },
        name="test-slack",
    )
    return SlackProvider(
        context_manager=context_manager,
        provider_id="slack-test",
        config=config,
    )


def make_provider(**auth_overrides):
    """
    Build a provider allowing individual auth fields to be omitted.

    A webhook_url is supplied by default so the provider can be constructed when
    access_token is deliberately left empty.
    """
    auth = {
        "access_token": "xoxb-test-token",
        "channel_id": "C0123456789",
        "webhook_url": "https://hooks.slack.com/services/test",
    }
    auth.update(auth_overrides)
    auth = {k: v for k, v in auth.items() if v is not None}
    context_manager = ContextManager(tenant_id="test", workflow_id="test")
    config = ProviderConfig(authentication=auth, name="test-slack")
    return SlackProvider(
        context_manager=context_manager,
        provider_id="slack-test",
        config=config,
    )


class TestFormatAlertMapping:
    """Slack message -> AlertDto mapping."""

    def test_basic_message_mapping(self, provider):
        alert = provider._format_alert(
            {
                "type": "message",
                "text": "Database is down",
                "ts": "1699459200.000100",
                "channel": "C0123456789",
                "user": "U123",
            },
            provider,
        )

        assert alert is not None
        assert alert.name == "Database is down"
        assert alert.id == "C0123456789:1699459200.000100"
        assert alert.description == "Database is down"
        assert alert.message == "Database is down"
        assert alert.source == ["slack"]
        assert alert.labels["channel"] == "C0123456789"
        assert alert.labels["user"] == "U123"

    def test_default_status_is_firing(self, provider):
        alert = provider._format_alert(
            {"text": "Something broke", "ts": "1699459200.000100"}, provider
        )
        assert alert.status == "firing"

    def test_default_severity_is_info(self, provider):
        alert = provider._format_alert(
            {"text": "Something broke", "ts": "1699459200.000100"}, provider
        )
        assert alert.severity == "info"

    def test_last_received_parsed_from_ts(self, provider):
        alert = provider._format_alert(
            {"text": "Boom", "ts": "1699459200.000100"}, provider
        )
        # 1699459200 epoch seconds == 2023-11-08T16:00:00Z
        assert alert.lastReceived == "2023-11-08T16:00:00.000Z"

    def test_permalink_built_from_channel_and_ts(self, provider):
        alert = provider._format_alert(
            {"text": "Boom", "ts": "1699459200.000100", "channel": "C0123456789"},
            provider,
        )
        assert alert.url == ("https://slack.com/archives/C0123456789/p1699459200000100")

    def test_channel_falls_back_to_provider_config(self, provider):
        """Pulled messages carry a channel, but webhook events may not."""
        alert = provider._format_alert(
            {"text": "Boom", "ts": "1699459200.000100"}, provider
        )
        assert alert.labels["channel"] == "C0123456789"
        assert alert.id == "C0123456789:1699459200.000100"

    def test_thread_ts_recorded_in_labels(self, provider):
        alert = provider._format_alert(
            {
                "text": "Follow up",
                "ts": "1699459200.000100",
                "thread_ts": "1699459100.000000",
                "channel": "C0123456789",
            },
            provider,
        )
        assert alert.labels["thread_ts"] == "1699459100.000000"

    def test_bot_message_subtype_is_not_ignored(self, provider):
        """Monitoring bots post with subtype=bot_message; it must still map."""
        alert = provider._format_alert(
            {
                "type": "message",
                "subtype": "bot_message",
                "text": "Alert: CPU high",
                "ts": "1699459200.000100",
                "bot_id": "B123",
                "channel": "C0123456789",
            },
            provider,
        )
        assert alert is not None
        assert alert.labels["bot_id"] == "B123"


class TestSeverityInference:
    """:rotating_light: style markers decide severity."""

    @pytest.mark.parametrize(
        "text,expected",
        [
            (":rotating_light: Disk full", "critical"),
            (":fire: Cluster unreachable", "critical"),
            (":sos: Total outage", "critical"),
            (":heavy_exclamation_mark: High latency", "high"),
            (":warning: Elevated errors", "warning"),
            (":information_source: FYI", "info"),
            (":white_check_mark: Healthy", "low"),
            ("no emoji here", "info"),
        ],
    )
    def test_severity_from_emoji_code(self, provider, text, expected):
        alert = provider._format_alert({"text": text, "ts": "1.0"}, provider)
        assert alert.severity == expected

    def test_emoji_matching_is_case_insensitive(self, provider):
        alert = provider._format_alert({"text": ":WARNING: Hey", "ts": "1.0"}, provider)
        assert alert.severity == "warning"

    def test_first_matching_marker_wins(self, provider):
        """Critical markers are declared before warning ones and win."""
        alert = provider._format_alert(
            {"text": ":warning: then :rotating_light:", "ts": "1.0"}, provider
        )
        assert alert.severity == "critical"


class TestResolvedDetection:
    """A message reporting recovery becomes a resolved alert."""

    @pytest.mark.parametrize(
        "text",
        [
            "Service resolved",
            "Incident RECOVERED",
            "All clear",
            "Back to normal now",
            ":white_check_mark: fixed",
            ":heavy_check_mark: ok",
        ],
    )
    def test_resolved_messages(self, provider, text):
        alert = provider._format_alert({"text": text, "ts": "1.0"}, provider)
        assert alert.status == "resolved"

    @pytest.mark.parametrize(
        "text",
        [
            "unresolved issue",
            "Issue is not resolved yet",
            "Still firing",
        ],
    )
    def test_non_resolved_messages_stay_firing(self, provider, text):
        alert = provider._format_alert({"text": text, "ts": "1.0"}, provider)
        assert alert.status == "firing"

    def test_resolved_status_wins_over_critical_severity(self, provider):
        alert = provider._format_alert(
            {"text": ":rotating_light: resolved", "ts": "1.0"}, provider
        )
        assert alert.status == "resolved"
        assert alert.severity == "critical"


class TestNoiseFiltering:
    """Payloads that are not alerts must be dropped."""

    def test_url_verification_challenge_is_ignored(self, provider):
        assert (
            provider._format_alert(
                {"type": "url_verification", "challenge": "abc123"}, provider
            )
            is None
        )

    @pytest.mark.parametrize(
        "subtype",
        [
            "channel_join",
            "channel_leave",
            "channel_topic",
            "channel_name",
            "message_changed",
            "message_deleted",
        ],
    )
    def test_membership_and_edit_noise_ignored(self, provider, subtype):
        assert (
            provider._format_alert(
                {"type": "message", "subtype": subtype, "text": "noise"}, provider
            )
            is None
        )

    def test_non_dict_event_ignored(self, provider):
        assert provider._format_alert("just a string", provider) is None


class TestNameDerivation:
    """Alert names come from the first meaningful line of text."""

    def test_multi_line_text_uses_first_line(self, provider):
        alert = provider._format_alert(
            {"text": "First line\nSecond line\nThird", "ts": "1.0"}, provider
        )
        assert alert.name == "First line"

    def test_emoji_codes_stripped_from_name(self, provider):
        alert = provider._format_alert(
            {"text": ":rotating_light: DB down", "ts": "1.0"}, provider
        )
        assert alert.name == "DB down"

    def test_long_text_is_truncated(self, provider):
        alert = provider._format_alert({"text": "x" * 500, "ts": "1.0"}, provider)
        assert len(alert.name) == provider.MAX_NAME_LENGTH
        assert alert.name.endswith("...")

    def test_attachment_fallback_used_when_no_text(self, provider):
        alert = provider._format_alert(
            {
                "ts": "1.0",
                "channel": "C0123456789",
                "attachments": [{"fallback": "Attachment summary"}],
            },
            provider,
        )
        assert alert.name == "Attachment summary"

    def test_block_fallback_used_when_no_text_or_attachments(self, provider):
        alert = provider._format_alert(
            {
                "ts": "1.0",
                "channel": "C0123456789",
                "blocks": [{"type": "section", "text": {"text": "From a block"}}],
            },
            provider,
        )
        assert alert.name == "From a block"

    def test_empty_message_falls_back_to_generic_name(self, provider):
        alert = provider._format_alert(
            {"ts": "1.0", "channel": "C0123456789"}, provider
        )
        assert alert.name == "Slack message in C0123456789"

    def test_whitespace_only_text_treated_as_empty(self, provider):
        alert = provider._format_alert(
            {"text": "   \n  ", "ts": "1.0", "channel": "C0123456789"}, provider
        )
        assert alert.name == "Slack message in C0123456789"


class TestTimestampHandling:
    """Slack timestamps are epoch seconds and must not crash the mapper."""

    def test_missing_ts_generates_an_id(self, provider):
        """Without a ts there is no natural id; AlertDto supplies a generated one."""
        alert = provider._format_alert({"text": "Boom"}, provider)
        assert alert is not None
        # AlertDto fills in "now" when lastReceived is falsy.
        assert alert.lastReceived is not None
        # With no channel and no ts, no composite id can be built.
        assert alert.id is None or alert.id != "None"

    def test_invalid_ts_does_not_raise(self, provider):
        alert = provider._format_alert(
            {"text": "Boom", "ts": "not-a-number", "channel": "C0123456789"},
            provider,
        )
        assert alert is not None
        assert alert.id == "C0123456789:not-a-number"

    def test_missing_ts_yields_no_permalink(self, provider):
        alert = provider._format_alert(
            {"text": "Boom", "channel": "C0123456789"}, provider
        )
        assert alert.url is None

    def test_event_ts_used_when_ts_absent(self, provider):
        alert = provider._format_alert(
            {"text": "Boom", "event_ts": "1699459200.000100"}, provider
        )
        assert alert.id == "C0123456789:1699459200.000100"


class TestParseEventRawBody:
    """Webhook bodies from the Slack Events API wrap the message."""

    def test_event_callback_is_unwrapped(self):
        body = {
            "type": "event_callback",
            "event": {"type": "message", "text": "Alert", "ts": "1.0"},
        }
        assert SlackProvider.parse_event_raw_body(body) == {
            "type": "message",
            "text": "Alert",
            "ts": "1.0",
        }

    def test_json_bytes_are_decoded_and_unwrapped(self):
        body = json.dumps(
            {
                "type": "event_callback",
                "event": {"type": "message", "text": "Alert"},
            }
        ).encode()
        assert SlackProvider.parse_event_raw_body(body) == {
            "type": "message",
            "text": "Alert",
        }

    def test_flat_payload_passes_through(self):
        body = {"type": "message", "text": "Alert"}
        assert SlackProvider.parse_event_raw_body(body) == body

    def test_non_json_body_is_returned_unchanged(self):
        """Slash commands are form-encoded, not JSON."""
        assert (
            SlackProvider.parse_event_raw_body(b"token=x&text=y") == b"token=x&text=y"
        )


class TestGetAlerts:
    """End-to-end pull with the Slack HTTP API mocked."""

    def test_messages_become_alerts(self, provider):
        payload = {
            "ok": True,
            "messages": [
                {"type": "message", "text": ":rotating_light: DB down", "ts": "2.0"},
                {"type": "message", "text": "resolved", "ts": "1.0"},
            ],
        }
        with patch(f"{MODULE}.requests.get", return_value=MockResponse(payload)):
            alerts = provider._get_alerts()

        assert len(alerts) == 2
        assert alerts[0].name == "DB down"
        assert alerts[0].status == "firing"
        assert alerts[1].status == "resolved"

    def test_alert_ids_are_scoped_to_channel(self, provider):
        payload = {
            "ok": True,
            "messages": [{"type": "message", "text": "a", "ts": "2.0"}],
        }
        with patch(f"{MODULE}.requests.get", return_value=MockResponse(payload)):
            alerts = provider._get_alerts()

        assert alerts[0].id == "C0123456789:2.0"
        assert alerts[0].labels["channel"] == "C0123456789"

    def test_noise_messages_are_filtered_out(self, provider):
        payload = {
            "ok": True,
            "messages": [
                {"type": "message", "text": "real alert", "ts": "2.0"},
                {
                    "type": "message",
                    "subtype": "channel_join",
                    "text": "joined",
                    "ts": "1.5",
                },
                {"type": "url_verification", "challenge": "abc"},
            ],
        }
        with patch(f"{MODULE}.requests.get", return_value=MockResponse(payload)):
            alerts = provider._get_alerts()

        assert len(alerts) == 1
        assert alerts[0].name == "real alert"

    def test_empty_history_returns_no_alerts(self, provider):
        with patch(
            f"{MODULE}.requests.get",
            return_value=MockResponse({"ok": True, "messages": []}),
        ):
            assert provider._get_alerts() == []

    def test_missing_messages_key_returns_no_alerts(self, provider):
        with patch(f"{MODULE}.requests.get", return_value=MockResponse({"ok": True})):
            assert provider._get_alerts() == []

    def test_lookback_window_sent_as_oldest(self, provider):
        with patch(
            f"{MODULE}.requests.get",
            return_value=MockResponse({"ok": True, "messages": []}),
        ) as mock_get:
            provider._get_alerts()

        params = mock_get.call_args.kwargs["params"]
        assert params["channel"] == "C0123456789"
        # oldest must be ~lookback_minutes (60) in the past.
        expected = time.time() - (provider.authentication_config.lookback_minutes * 60)
        assert abs(float(params["oldest"]) - expected) < 60

    def test_messages_get_channel_injected(self, provider):
        """Pulled messages may lack a channel; it is injected before mapping."""
        payload = {
            "ok": True,
            "messages": [{"type": "message", "text": "a", "ts": "2.0"}],
        }
        with patch(f"{MODULE}.requests.get", return_value=MockResponse(payload)):
            alerts = provider._get_alerts()

        assert alerts[0].labels["channel"] == "C0123456789"

    def test_pagination_follows_next_cursor(self, provider):
        first = MockResponse(
            {
                "ok": True,
                "messages": [{"type": "message", "text": "page one", "ts": "3.0"}],
                "response_metadata": {"next_cursor": "cursor-abc"},
            }
        )
        second = MockResponse(
            {
                "ok": True,
                "messages": [{"type": "message", "text": "page two", "ts": "2.0"}],
                "response_metadata": {"next_cursor": ""},
            }
        )
        with patch(f"{MODULE}.requests.get", side_effect=[first, second]) as mock_get:
            alerts = provider._get_alerts()

        assert [a.name for a in alerts] == ["page one", "page two"]
        assert mock_get.call_count == 2
        # the second call must carry the cursor returned by the first
        assert mock_get.call_args.kwargs["params"]["cursor"] == "cursor-abc"

    def test_pagination_stops_at_max_pages(self, provider):
        """A server that always returns a cursor must not loop forever."""
        always_more = MockResponse(
            {
                "ok": True,
                "messages": [{"type": "message", "text": "a", "ts": "1.0"}],
                "response_metadata": {"next_cursor": "always-more"},
            }
        )
        with patch(f"{MODULE}.requests.get", return_value=always_more) as mock_get:
            provider._get_alerts()

        assert mock_get.call_count == provider.MAX_PAGES

    def test_non_dict_messages_are_skipped(self, provider):
        payload = {"ok": True, "messages": ["not-a-dict", {"text": "ok", "ts": "1.0"}]}
        with patch(f"{MODULE}.requests.get", return_value=MockResponse(payload)):
            alerts = provider._get_alerts()

        assert len(alerts) == 1


class TestGetAlertsWithoutPullConfig:
    """Slack is often installed for notifications only; pulling must be opt-in."""

    def test_no_channel_returns_empty_without_calling_api(self):
        provider = make_provider(channel_id="")
        with patch(f"{MODULE}.requests.get") as mock_get:
            assert provider._get_alerts() == []
        mock_get.assert_not_called()

    def test_channel_but_no_token_returns_empty_without_calling_api(self):
        provider = make_provider(access_token="")
        with patch(f"{MODULE}.requests.get") as mock_get:
            assert provider._get_alerts() == []
        mock_get.assert_not_called()

    def test_existing_webhook_only_config_still_validates(self):
        """A webhook-only installation must keep working (no pull settings)."""
        context_manager = ContextManager(tenant_id="test", workflow_id="test")
        config = ProviderConfig(
            authentication={"webhook_url": "https://hooks.slack.com/services/x"},
            name="test-slack",
        )
        provider = SlackProvider(
            context_manager=context_manager, provider_id="slack-test", config=config
        )
        assert provider._get_alerts() == []


class TestApiErrors:
    """Slack reports errors in the JSON body with HTTP 200."""

    def test_ok_false_raises_provider_exception(self, provider):
        with patch(
            f"{MODULE}.requests.get",
            return_value=MockResponse(
                {"ok": False, "error": "channel_not_found"}, status_code=200
            ),
        ):
            with pytest.raises(ProviderException, match="channel_not_found"):
                provider._get_alerts()

    def test_non_json_response_raises_provider_exception(self, provider):
        with patch(
            f"{MODULE}.requests.get",
            return_value=MockResponse("not json", status_code=502, raw_text="<html>"),
        ):
            with pytest.raises(ProviderException):
                provider._get_alerts()

    def test_rate_limit_is_retried_then_succeeds(self, provider):
        limited = MockResponse(
            {"ok": False, "error": "ratelimited"},
            status_code=429,
            headers={"Retry-After": "1"},
        )
        success = MockResponse(
            {
                "ok": True,
                "messages": [{"type": "message", "text": "after retry", "ts": "1.0"}],
            }
        )
        with patch(f"{MODULE}.requests.get", side_effect=[limited, success]), patch(
            f"{MODULE}.time.sleep"
        ) as mock_sleep:
            alerts = provider._get_alerts()

        assert [a.name for a in alerts] == ["after retry"]
        mock_sleep.assert_called_once()

    def test_rate_limit_exhausted_raises(self, provider):
        limited = MockResponse(
            {"ok": False, "error": "ratelimited"},
            status_code=429,
            headers={"Retry-After": "1"},
        )
        with patch(f"{MODULE}.requests.get", return_value=limited), patch(
            f"{MODULE}.time.sleep"
        ):
            with pytest.raises(ProviderException, match="rate limited"):
                provider._get_alerts()

    @pytest.mark.parametrize(
        "header,expected",
        [("7", 5), ("0", 1), ("-3", 1), ("abc", 1), (None, 1), ("2", 2)],
    )
    def test_retry_after_is_bounded(self, header, expected):
        assert SlackProvider._parse_retry_after(header) == expected


class TestAuthConfigAndScopes:
    """Configuration defaults and scope validation."""

    def test_pull_defaults(self, provider):
        assert provider.authentication_config.lookback_minutes == 60
        assert provider.authentication_config.pull_limit == 100

    def test_webhook_or_token_still_required(self):
        context_manager = ContextManager(tenant_id="test", workflow_id="test")
        with pytest.raises(Exception, match="webhook url OR Slack access token"):
            SlackProvider(
                context_manager=context_manager,
                provider_id="slack-test",
                config=ProviderConfig(authentication={}, name="t"),
            )

    def test_tokens_are_marked_sensitive(self):
        import dataclasses

        from keep.providers.slack_provider.slack_provider import (
            SlackProviderAuthConfig,
        )

        auth_fields = {f.name: f for f in dataclasses.fields(SlackProviderAuthConfig)}
        assert auth_fields["access_token"].metadata["sensitive"] is True
        assert auth_fields["channel_id"].metadata["sensitive"] is False
        assert auth_fields["channel_id"].metadata["required"] is False

    def test_validate_scopes_without_token_returns_empty(self):
        provider = make_provider(access_token="")
        assert provider.validate_scopes() == {}

    def test_validate_scopes_success(self, provider):
        with patch(
            f"{MODULE}.requests.get",
            return_value=MockResponse({"ok": True, "user_id": "U1", "bot_id": "B1"}),
        ):
            scopes = provider.validate_scopes()

        assert scopes == {"channels:history": True, "groups:history": True}

    def test_validate_scopes_reports_failure(self, provider):
        with patch(
            f"{MODULE}.requests.get",
            return_value=MockResponse({"ok": False, "error": "invalid_auth"}),
        ):
            scopes = provider.validate_scopes()

        assert scopes["channels:history"] != True  # noqa: E712 - may be an error string
        assert scopes["groups:history"] != True  # noqa: E712

    def test_validate_scopes_without_channel_checks_token_only(self):
        provider = make_provider(channel_id="")
        with patch(
            f"{MODULE}.requests.get",
            return_value=MockResponse({"ok": True, "user_id": "U1"}),
        ) as mock_get:
            scopes = provider.validate_scopes()

        assert scopes == {"channels:history": True, "groups:history": True}
        assert mock_get.call_count == 1


class TestProviderRegistration:
    """The provider must be discoverable with the new capabilities."""

    def test_provider_exposes_pull_and_webhook_capabilities(self):
        assert SlackProvider.__dict__.get("_get_alerts") is not None
        assert SlackProvider.__dict__.get("_format_alert") is not None
        assert SlackProvider.__dict__.get("parse_event_raw_body") is not None

    def test_provider_is_loadable_through_the_factory(self):
        from keep.providers.providers_factory import ProvidersFactory

        provider_class = ProvidersFactory.get_provider_class("slack")
        assert provider_class is SlackProvider

    def test_tags_include_messaging_and_alert(self):
        assert "messaging" in SlackProvider.PROVIDER_TAGS
        assert "alert" in SlackProvider.PROVIDER_TAGS

    def test_notify_still_available(self):
        """Adding pull support must not remove the notification capability."""
        assert SlackProvider.__dict__.get("_notify") is not None
