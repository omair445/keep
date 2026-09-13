"""
Slack provider is an interface for Slack messages.
"""

import dataclasses
import datetime
import json
import os
import re
import time
from typing import OrderedDict

import pydantic
import requests

from keep.api.models.alert import AlertDto, AlertSeverity, AlertStatus
from keep.contextmanager.contextmanager import ContextManager
from keep.exceptions.provider_exception import ProviderException
from keep.functions import utcnowtimestamp
from keep.providers.base.base_provider import BaseProvider
from keep.providers.models.provider_config import ProviderConfig, ProviderScope


@pydantic.dataclasses.dataclass
class SlackProviderAuthConfig:
    """Slack authentication configuration."""

    webhook_url: str = dataclasses.field(
        metadata={
            "required": True,
            "description": "Slack Webhook Url",
            "sensitive": True,
        },
        default="",
    )
    access_token: str = dataclasses.field(
        metadata={
            "description": "For access token installation flow, use Keep UI",
            "required": False,
            "sensitive": True,
            "hidden": True,
        },
        default="",
    )
    channel_id: str = dataclasses.field(
        metadata={
            "required": False,
            "description": "Slack channel ID to pull alerts from (for example C0123456789)",
            "sensitive": False,
            "hint": "Required to pull alerts. The token must be able to read this channel's history.",
        },
        default="",
    )
    lookback_minutes: int = dataclasses.field(
        metadata={
            "required": False,
            "description": "How far back each pull looks for messages, in minutes",
            "sensitive": False,
        },
        default=60,
    )
    pull_limit: int = dataclasses.field(
        metadata={
            "required": False,
            "description": "Maximum number of messages fetched per Slack API page (1-1000)",
            "sensitive": False,
        },
        default=100,
    )


class SlackProvider(BaseProvider):
    """Send alert message to Slack and pull alerts from a Slack channel."""

    PROVIDER_DISPLAY_NAME = "Slack"
    OAUTH2_URL = os.environ.get("SLACK_OAUTH2_URL")
    SLACK_CLIENT_ID = os.environ.get("SLACK_CLIENT_ID")
    SLACK_CLIENT_SECRET = os.environ.get("SLACK_CLIENT_SECRET")
    SLACK_API = "https://slack.com/api"
    PROVIDER_CATEGORY = ["Collaboration"]
    PROVIDER_TAGS = ["messaging", "alert"]
    PROVIDER_SCOPES = [
        ProviderScope(
            name="channels:history",
            description="Read messages from public Slack channels",
            mandatory=False,
            documentation_url="https://api.slack.com/scopes/channels:history",
        ),
        ProviderScope(
            name="groups:history",
            description="Read messages from private Slack channels",
            mandatory=False,
            documentation_url="https://api.slack.com/scopes/groups:history",
        ),
    ]

    # Slack messages carry no native severity, so it is inferred from the emoji
    # reactions/codes the alerting bot puts in the message. First match wins.
    SEVERITY_EMOJI_MAP = {
        "rotating_light": AlertSeverity.CRITICAL.value,
        "fire": AlertSeverity.CRITICAL.value,
        "sos": AlertSeverity.CRITICAL.value,
        "heavy_exclamation_mark": AlertSeverity.HIGH.value,
        "exclamation": AlertSeverity.HIGH.value,
        "warning": AlertSeverity.WARNING.value,
        "information_source": AlertSeverity.INFO.value,
        "white_check_mark": AlertSeverity.LOW.value,
        "heavy_check_mark": AlertSeverity.LOW.value,
    }
    DEFAULT_SEVERITY = AlertSeverity.INFO.value

    # A message is treated as resolved when the alerting bot says so.
    # Word boundaries are used so that "unresolved" does not match "resolved".
    RESOLVED_KEYWORDS = ("resolved", "recovered", "all clear", "back to normal")
    RESOLVED_EMOJI = ("white_check_mark", "heavy_check_mark")
    # Negated phrasings must not be read as a recovery. These are removed from the
    # text before the keyword scan, otherwise "not resolved" would report as resolved.
    RESOLVED_NEGATIONS = (
        "not resolved",
        "not yet resolved",
        "isn't resolved",
        "isnt resolved",
        "no longer resolved",
        "not recovered",
        "not all clear",
        "unresolved",
    )

    IGNORED_EVENT_TYPES = ("url_verification",)
    # Membership/editing noise that is never an alert. Note that "bot_message" is
    # deliberately not ignored: monitoring bots usually post with that subtype.
    IGNORED_SUBTYPES = (
        "channel_join",
        "channel_leave",
        "channel_topic",
        "channel_purpose",
        "channel_name",
        "channel_archive",
        "channel_unarchive",
        "message_changed",
        "message_deleted",
    )

    EMOJI_CODE_PATTERN = re.compile(r":[a-z0-9_+\-]+:")
    MAX_NAME_LENGTH = 200
    MAX_PAGES = 10
    REQUEST_TIMEOUT_SECONDS = 30

    def __init__(
        self, context_manager: ContextManager, provider_id: str, config: ProviderConfig
    ):
        super().__init__(context_manager, provider_id, config)

    def validate_config(self):
        self.authentication_config = SlackProviderAuthConfig(
            **self.config.authentication
        )
        if (
            not self.authentication_config.webhook_url
            and not self.authentication_config.access_token
        ):
            raise Exception("Slack webhook url OR Slack access token is required")

    def validate_scopes(self) -> dict[str, bool | str]:
        """
        Validate that the configured token can read the configured channel's history.

        Slack does not expose which granular history scope was actually granted, so
        both history scopes report the outcome of the same probe: a successful
        ``auth.test`` plus (when a channel is configured) a successful one-message
        ``conversations.history`` call.
        """
        if not self.authentication_config.access_token:
            # Webhook-only installations have no token-backed scopes to validate.
            return {}

        try:
            auth = self._slack_api_call("auth.test", {})
        except Exception as e:
            self.logger.error("Failed to validate Slack token", extra={"error": str(e)})
            return {
                "channels:history": str(e),
                "groups:history": str(e),
            }

        if auth.get("user_id") is None and auth.get("bot_id") is None:
            return {
                "channels:history": False,
                "groups:history": False,
            }

        if not self.authentication_config.channel_id:
            # A valid token is all we can verify without a channel to read from.
            return {"channels:history": True, "groups:history": True}

        try:
            self._slack_api_call(
                "conversations.history",
                {"channel": self.authentication_config.channel_id, "limit": 1},
            )
        except Exception as e:
            self.logger.error(
                "Failed to read Slack channel history",
                extra={
                    "channel": self.authentication_config.channel_id,
                    "error": str(e),
                },
            )
            return {"channels:history": str(e), "groups:history": str(e)}

        return {"channels:history": True, "groups:history": True}

    def _slack_api_call(self, method: str, params: dict) -> dict:
        """
        Call a Slack Web API method with the configured access token.

        Retries once when Slack rate limits the request (HTTP 429), honouring the
        ``Retry-After`` header up to ``self.MAX_PAGES`` seconds.
        """
        url = f"{SlackProvider.SLACK_API}/{method}"
        headers = {
            "Authorization": f"Bearer {self.authentication_config.access_token}",
        }
        last_retry_after = 0
        for attempt in range(2):
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=SlackProvider.REQUEST_TIMEOUT_SECONDS,
            )
            if response.status_code == 429:
                last_retry_after = self._parse_retry_after(
                    response.headers.get("Retry-After")
                )
                if attempt == 0:
                    self.logger.warning(
                        "Slack rate limited the request, retrying",
                        extra={"method": method, "retry_after": last_retry_after},
                    )
                    time.sleep(last_retry_after)
                    continue
                raise ProviderException(
                    f"Slack API {method} was rate limited and did not recover "
                    f"(retry after {last_retry_after}s)"
                )

            try:
                payload = response.json()
            except ValueError:
                raise ProviderException(
                    f"Slack API {method} returned a non-JSON response: {response.text}"
                )

            if not response.ok or not payload.get("ok"):
                raise ProviderException(
                    f"Slack API {method} failed: {payload.get('error', response.text)}"
                )

            return payload

        # Unreachable: the loop either returns or raises.
        raise ProviderException(f"Slack API {method} failed after retrying")

    @staticmethod
    def _parse_retry_after(value: str | None) -> int:
        """Parse the ``Retry-After`` header into a small, bounded number of seconds."""
        try:
            retry_after = int(value)
        except (TypeError, ValueError):
            return 1
        return max(1, min(retry_after, 5))

    def _fetch_messages(self) -> list[dict]:
        """
        Fetch recent messages from the configured channel, newest first.

        Paginates through ``conversations.history`` up to ``MAX_PAGES`` pages and
        injects the channel ID into every message so the formatter can build an
        alert ID and permalink without extra API calls.
        """
        channel = self.authentication_config.channel_id
        oldest = time.time() - (self.authentication_config.lookback_minutes * 60)
        params = {
            "channel": channel,
            "limit": max(1, min(self.authentication_config.pull_limit, 1000)),
            "oldest": f"{oldest:.6f}",
        }

        messages: list[dict] = []
        cursor = None
        for page in range(self.MAX_PAGES):
            if cursor:
                params["cursor"] = cursor
            payload = self._slack_api_call("conversations.history", params)
            for message in payload.get("messages") or []:
                if not isinstance(message, dict):
                    continue
                message["channel"] = channel
                messages.append(message)

            cursor = (payload.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                break
            self.logger.info(
                "Fetching next page of Slack history",
                extra={"channel": channel, "page": page + 2},
            )

        return messages

    def _get_alerts(self) -> list[AlertDto]:
        """
        Pull alerts from the configured Slack channel.

        Every non-noise message in the lookback window becomes an alert. Thread
        replies are not fetched separately; a threaded update is only seen when the
        parent message is itself in the window.
        """
        # Pulling is opt-in per installation. Slack is widely used for notifications
        # only, so a provider without the pull settings returns no alerts instead of
        # erroring on every scheduled pull.
        if not self.authentication_config.channel_id:
            self.logger.debug("No channel_id configured, skipping Slack alert pulling")
            return []
        if not self.authentication_config.access_token:
            self.logger.warning(
                "channel_id is configured but access_token is missing, "
                "cannot pull alerts from Slack"
            )
            return []

        self.logger.info(
            "Pulling alerts from Slack channel",
            extra={
                "channel": self.authentication_config.channel_id,
                "lookback_minutes": self.authentication_config.lookback_minutes,
            },
        )

        alerts = []
        for message in self._fetch_messages():
            alert = self._format_alert(message, self)
            if alert is not None:
                alerts.append(alert)

        self.logger.info(
            "Pulled alerts from Slack channel",
            extra={
                "channel": self.authentication_config.channel_id,
                "count": len(alerts),
            },
        )
        return alerts

    @classmethod
    def _format_alert(
        cls, event: dict, provider_instance: "BaseProvider" = None
    ) -> AlertDto | None:
        """
        Map a Slack message (pulled from history or pushed as a webhook event) to an
        AlertDto.

        Returns None for payloads that are not alerts, such as Slack's URL
        verification challenge and channel membership noise.
        """
        if not isinstance(event, dict):
            return None
        if event.get("type") in cls.IGNORED_EVENT_TYPES:
            return None
        if event.get("subtype") in cls.IGNORED_SUBTYPES:
            return None

        channel = event.get("channel") or event.get("channel_id")
        if not channel and provider_instance is not None:
            channel = provider_instance.authentication_config.channel_id

        text = cls._pick_message_text(event)
        ts = event.get("ts") or event.get("event_ts")

        name = cls._message_name(text, channel)
        labels = {}
        if channel:
            labels["channel"] = channel
        for field in ("user", "bot_id", "team", "thread_ts"):
            if event.get(field):
                labels[field] = event[field]

        return AlertDto(
            id=f"{channel}:{ts}" if channel and ts else ts,
            name=name,
            status=(
                AlertStatus.RESOLVED.value
                if cls._is_resolved(text)
                else AlertStatus.FIRING.value
            ),
            severity=cls._extract_severity(text),
            description=text or None,
            message=text or None,
            lastReceived=cls._format_ts(ts),
            url=cls._build_permalink(channel, ts),
            labels=labels,
            source=["slack"],
        )

    @staticmethod
    def parse_event_raw_body(raw_body: bytes | dict) -> dict:
        """
        Unwrap a Slack Events API callback into the message event it carries.

        Slash commands and outgoing webhooks are already flat payloads, so they are
        returned as-is.
        """
        if isinstance(raw_body, dict):
            payload = raw_body
        else:
            try:
                payload = json.loads(raw_body)
            except (TypeError, ValueError):
                # Non-JSON bodies (for example slash commands) are handled by the caller.
                return raw_body

        if not isinstance(payload, dict):
            return payload

        if payload.get("type") == "event_callback" and isinstance(
            payload.get("event"), dict
        ):
            return payload["event"]
        return payload

    @classmethod
    def _pick_message_text(cls, event: dict) -> str:
        """Return the best available human-readable text for a Slack message."""
        text = (event.get("text") or "").strip()
        if text:
            return text

        for attachment in event.get("attachments") or []:
            if not isinstance(attachment, dict):
                continue
            for key in ("fallback", "title", "text", "pretext"):
                value = (attachment.get(key) or "").strip()
                if value:
                    return value

        for block in event.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            block_text = ((block.get("text") or {}).get("text") or "").strip()
            if block_text:
                return block_text

        return ""

    @classmethod
    def _message_name(cls, text: str, channel: str | None) -> str:
        """Build a readable alert name from the first non-empty line of a message."""
        cleaned = cls.EMOJI_CODE_PATTERN.sub(" ", text)
        first_line = next(
            (" ".join(line.split()) for line in cleaned.splitlines() if line.strip()),
            "",
        )
        if not first_line:
            return f"Slack message in {channel}" if channel else "Slack message"
        if len(first_line) > cls.MAX_NAME_LENGTH:
            return first_line[: cls.MAX_NAME_LENGTH - 3].rstrip() + "..."
        return first_line

    @classmethod
    def _extract_severity(cls, text: str) -> str:
        """Infer severity from the first recognised emoji code in the message."""
        lowered = text.lower()
        for emoji, severity in cls.SEVERITY_EMOJI_MAP.items():
            if f":{emoji}:" in lowered:
                return severity
        return cls.DEFAULT_SEVERITY

    @classmethod
    def _is_resolved(cls, text: str) -> bool:
        """Detect whether a Slack message reports that an alert was resolved."""
        lowered = text.lower()
        # Drop negated phrasings first so the keyword scan below cannot match them.
        for negation in cls.RESOLVED_NEGATIONS:
            lowered = lowered.replace(negation, " ")
        for emoji in cls.RESOLVED_EMOJI:
            if f":{emoji}:" in lowered:
                return True
        for keyword in cls.RESOLVED_KEYWORDS:
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                return True
        return False

    @staticmethod
    def _format_ts(ts: str | None) -> str | None:
        """Convert a Slack timestamp (epoch seconds as a string) to ISO-8601 UTC."""
        if not ts:
            return None
        try:
            return datetime.datetime.fromtimestamp(
                float(ts), tz=datetime.timezone.utc
            ).isoformat()
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _build_permalink(channel: str | None, ts: str | None) -> str | None:
        """
        Build the message permalink.

        The generic ``slack.com/archives`` form is used so no extra API call is
        needed; Slack redirects it to the correct workspace.
        """
        if not channel or not ts:
            return None
        return f"https://slack.com/archives/{channel}/p{str(ts).replace('.', '')}"

    def dispose(self):
        """
        No need to dispose of anything, so just do nothing.
        """
        pass

    @staticmethod
    def oauth2_logic(**payload) -> dict:
        """
        Logic for handling oauth2 callback.

        Args:
            payload (dict): The payload from the oauth2 callback.

        Returns:
            dict: The provider configuration.
        """
        code = payload.get("code")
        if not code:
            raise Exception("No code provided")
        exchange_request_payload = {
            **payload,
            "client_id": SlackProvider.SLACK_CLIENT_ID,
            "client_secret": SlackProvider.SLACK_CLIENT_SECRET,
        }
        response = requests.post(
            f"{SlackProvider.SLACK_API}/oauth.v2.access",
            data=exchange_request_payload,
        )
        response_json = response.json()
        if not response.ok or not response_json.get("ok"):
            raise Exception(
                response_json.get("error"),
            )
        new_provider_info = {"access_token": response_json.get("access_token")}

        team_name = response_json.get("team", {}).get("name")
        if team_name:
            # replacing dots to prevent problems in workflows
            new_provider_info["provider_name"] = team_name.replace(".", "")

        return new_provider_info

    def _notify_reaction(self, channel: str, emoji: str, timestamp: str):
        if not self.authentication_config.access_token:
            raise ProviderException("Access token is required to notify reaction")

        self.logger.info(
            "Notifying reaction to Slack using",
            extra={
                "emoji": emoji,
                "channel": channel,
                "timestamp": timestamp,
            },
        )
        payload = {
            "channel": channel,
            "token": self.authentication_config.access_token,
            "name": emoji,
            "timestamp": timestamp,
        }
        response = requests.post(
            f"{SlackProvider.SLACK_API}/reactions.add",
            data=payload,
        )
        if not response.ok:
            raise ProviderException(
                f"Failed to notify reaction to Slack: {response.text}"
            )
        self.logger.info("Reaction notified to Slack")
        return response.json()

    def _notify(
        self,
        message="",
        blocks=[],
        channel="",
        slack_timestamp="",
        thread_timestamp="",
        attachments=[],
        username="",
        notification_type="message",
        **kwargs: dict,
    ):
        """
        Notify alert message to Slack using the Slack Incoming Webhook API
        https://api.slack.com/messaging/webhooks

        Args:
            message (str): The content of the message.
            blocks (list): The blocks of the message.
            channel (str): The channel to send the message
            slack_timestamp (str): The timestamp of the message to update
            thread_timestamp (str): The timestamp of the thread to send the message
            attachments (list): The attachments of the message.
            username (str): The username of the message.
            notification_type (str): The type of notification.
        """
        if notification_type == "reaction":
            return self._notify_reaction(
                channel=channel,
                emoji=message,
                timestamp=thread_timestamp,
            )

        notify_data = None
        self.logger.info(
            f"Notifying message to Slack using {'webhook' if self.authentication_config.webhook_url else 'access token'}",
            extra={
                "slack_message": message,
                "blocks": blocks,
                "channel": channel,
            },
        )
        if not message:
            if not blocks and not attachments:
                raise ProviderException(
                    "Message is required - see for example https://github.com/keephq/keep/blob/main/examples/workflows/slack_basic.yml#L16"
                )
        payload = OrderedDict(
            {
                "channel": channel,
            }
        )
        if message:
            payload["text"] = message
        if blocks:
            payload["blocks"] = (
                json.dumps(blocks)
                if isinstance(blocks, dict) or isinstance(blocks, list)
                else blocks
            )
        if attachments:
            payload["attachments"] = (
                json.dumps(attachments)
                if isinstance(attachments, dict) or isinstance(attachments, list)
                else blocks
            )
        if username:
            payload["username"] = username

        if self.authentication_config.webhook_url:
            # If attachments are present, we need to send them as the payload with nothing else
            # Also, do not encode the payload as json, but as x-www-form-urlencoded
            # Only reference I found for it is: https://getkeep.slack.com/services/B082F60L9GX?added=1 and
            # https://stackoverflow.com/questions/42993602/slack-chat-postmessage-attachment-gives-no-text
            if payload.get("attachments", None):
                payload["attachments"] = attachments
                response = requests.post(
                    self.authentication_config.webhook_url,
                    data={"payload": json.dumps(payload)},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
            else:
                response = requests.post(
                    self.authentication_config.webhook_url,
                    json=payload,
                )
            if not response.ok:
                raise ProviderException(
                    f"{self.__class__.__name__} failed to notify alert message to Slack: {response.text}"
                )
            notify_data = {"slack_timestamp": utcnowtimestamp()}
        elif self.authentication_config.access_token:
            if not channel:
                raise ProviderException("Channel is required (E.g. C12345)")
            self.logger.info(
                "Adding access token to payload",
                extra={
                    "tenant_id": self.context_manager.tenant_id,
                    "workflow_id": self.context_manager.workflow_id,
                    "provider_id": self.provider_id,
                    "access_token_truncated": self.authentication_config.access_token[
                        :5
                    ],
                },
            )
            payload["token"] = self.authentication_config.access_token
            if slack_timestamp == "" and thread_timestamp == "":
                self.logger.info("Sending a new message to Slack")
                method = "chat.postMessage"
            else:
                self.logger.info(f"Updating Slack message with ts: {slack_timestamp}")
                if slack_timestamp:
                    payload["ts"] = slack_timestamp
                    method = "chat.update"
                else:
                    method = "chat.postMessage"
                    payload["thread_ts"] = thread_timestamp

            if payload.get("attachments", None):
                payload["attachments"] = attachments
                if "token" not in payload:
                    self.logger.warning(
                        "Token is not in payload, adding it",
                        extra={
                            "tenant_id": self.context_manager.tenant_id,
                            "workflow_id": self.context_manager.workflow_id,
                            "provider_id": self.provider_id,
                        },
                    )
                    payload["token"] = self.authentication_config.access_token

            response = requests.post(
                f"{SlackProvider.SLACK_API}/{method}",
                json=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.authentication_config.access_token}",
                },
            )

            response_json = response.json()
            if not response.ok or not response_json.get("ok"):
                raise ProviderException(
                    f"Failed to notify alert message to Slack: {response_json.get('error')}"
                )
            notify_data = {"slack_timestamp": response_json["ts"]}
        self.logger.info("Message notified to Slack")
        return notify_data


if __name__ == "__main__":
    # Output debug messages
    import logging

    from keep.providers.providers_factory import ProvidersFactory

    logging.basicConfig(level=logging.DEBUG, handlers=[logging.StreamHandler()])
    context_manager = ContextManager(
        tenant_id="singletenant",
        workflow_id="test",
    )
    # Load environment variables
    import os

    slack_webhook_url = os.environ.get("SLACK_WEBHOOK_URL")

    # Initalize the provider and provider config
    context_manager = ContextManager(
        tenant_id="singletenant",
        workflow_id="test",
    )
    access_token = os.environ.get("SLACK_ACCESS_TOKEN")
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")

    if access_token:
        config = {
            "authentication": {"access_token": access_token},
        }
    elif webhook_url:
        config = {
            "authentication": {"webhook_url": webhook_url},
        }
    # you need some creds
    else:
        raise Exception("please provide either access token or webhook url")

    provider = ProvidersFactory.get_provider(
        context_manager,
        provider_id="slack-keephq",
        provider_type="slack",
        provider_config=config,
    )
    provider.notify(
        channel="C04P7QSG692",
        attachments=[
            {
                "fallback": "Plain-text summary of the attachment.",
                "color": "#2eb886",
                "title": "Slack API Documentation",
                "title_link": "https://api.slack.com/",
                "text": "Optional text that appears within the attachment",
                "footer": "Slack API",
                "footer_icon": "https://platform.slack-edge.com/img/default_application_icon.png",
            }
        ],
    )
