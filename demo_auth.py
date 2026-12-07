import base64
import binascii
import hmac
import os


def demo_auth_enabled():
    return os.getenv("DEMO_AUTH_ENABLED", "false").lower() == "true"


def valid_demo_credentials(authorization):
    password = os.getenv("DEMO_PASSWORD", "")

    if not password or not authorization:
        return False

    scheme, _, credentials = authorization.partition(" ")

    if scheme.lower() != "basic":
        return False

    try:
        decoded = base64.b64decode(
            credentials, validate=True
        ).decode("utf-8")
    except (ValueError, UnicodeError, binascii.Error):
        return False

    username, separator, supplied_password = decoded.partition(":")

    if not separator:
        return False

    username_ok = hmac.compare_digest(
        username.encode("utf-8"), b"demo"
    )

    password_ok = hmac.compare_digest(
        supplied_password.encode("utf-8"),
        password.encode("utf-8")
    )

    return username_ok and password_ok
