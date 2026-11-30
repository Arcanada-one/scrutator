"""Read the canary client credential on stdin and mint a short-lived reader token."""

import base64
import json
import sys
import urllib.parse
import urllib.request

TOKEN_URL = "https://auth.arcanada.ai/oidc/token"
MAX_CREDENTIAL = 65536


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def mint(secret: str) -> str:
    if not secret or len(secret) > MAX_CREDENTIAL:
        raise ValueError("invalid reader client credential")
    credentials = base64.b64encode(f"kb-observer:{secret}".encode()).decode()
    body = urllib.parse.urlencode(
        {"grant_type": "client_credentials", "scope": "kb:ltm.read", "resource": "urn:arcanada:scrutator:ltm"}
    ).encode()
    request = urllib.request.Request(
        TOKEN_URL,
        data=body,
        headers={
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "Arcanada-Scrutator-Deploy-Canary/1.0",
        },
    )
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=15) as response:
        data = response.read(MAX_CREDENTIAL + 1)
    if len(data) > MAX_CREDENTIAL:
        raise ValueError("token endpoint response is too large")
    token = json.loads(data).get("access_token")
    if not isinstance(token, str) or not token or "\r" in token or "\n" in token:
        raise ValueError("token endpoint returned an invalid access token")
    return token


if __name__ == "__main__":
    try:
        sys.stdout.write(mint(sys.stdin.read(MAX_CREDENTIAL + 1)))
    except (OSError, ValueError, AttributeError):
        raise SystemExit("could not mint the canary reader token") from None
