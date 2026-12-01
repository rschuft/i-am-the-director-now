"""The Hugging Face account this PC uses for the gated models, handled inside the app (W16c).

The Owner's decision of 2026-11-27: "We don't need it in the setup instructions, which users often skip, if the app just
supports the condition." One repository is gated: ``Lightricks/LTX-2.5`` (the video model, the length model, the dev
transformer). (Post-S13 W37 removed the second, ``Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients``.)

* **Access check** (:meth:`HubAccount.check_access`), before a download stages anything: is this PC signed in with a
  valid token (``whoami``), and has that account accepted each gated repository's license (``auth_check``)? The answer
  tells the two apart (``not_signed_in``, ``license``) or says the check could not reach Hugging Face (``network``).
* **Sign in / out** (:meth:`HubAccount.sign_in`, :meth:`HubAccount.sign_out`): a token typed in the page is validated
  with Hugging Face, then stored by the Hub library's own login (its standard per-user place, never a git credential
  helper); sign out is the library's logout. The app never keeps, logs or returns the token: it lives only in the
  request that carries it and in this call. Errors are said in fixed words (no library text, which could echo input).
* **Who** is signed in: only the account name is shown.

The library calls go through :class:`HubLibrary` (one place; tests hand in a fake, and never touch the real sign-in).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol

from i_am_the_director_now.domain.user_error import UserError

_log = logging.getLogger("i_am_the_director_now.models.hub_account")

TOKENS_URL = "https://huggingface.co/settings/tokens"
TOKEN_MAX = 400

OK = "ok"
NOT_SIGNED_IN = "not_signed_in"
LICENSE = "license"
NETWORK = "network"


def license_url(repo: str) -> str:
    return f"https://huggingface.co/{repo}"


class SignInRejected(UserError, ValueError):
    """The token could not be used (the message is fixed words: never the token, never the library's text)."""


class HubLike(Protocol):
    def whoami(self, token: str | None = None) -> dict[str, Any]: ...  # raises when not signed in / invalid
    def auth_check(self, repo_id: str) -> None: ...  # raises when the account cannot read the repository
    def login(self, token: str) -> None: ...
    def logout(self) -> None: ...


class HubLibrary:
    """The Hub library's own calls (huggingface_hub): the stored token is found and kept by the library."""

    def whoami(self, token: str | None = None) -> dict[str, Any]:
        from huggingface_hub import HfApi

        return HfApi().whoami(token=token)

    def auth_check(self, repo_id: str) -> None:
        from huggingface_hub import HfApi

        HfApi().auth_check(repo_id)

    def login(self, token: str) -> None:
        import huggingface_hub

        huggingface_hub.login(token=token, add_to_git_credential=False, skip_if_logged_in=False)

    def logout(self) -> None:
        import huggingface_hub

        huggingface_hub.logout()


def _kind(exc: BaseException) -> str:
    """What a failed library call means: not signed in (no token, or a token Hugging Face refuses), a license not
    accepted, or no answer."""
    try:
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalTokenNotFoundError, RepositoryNotFoundError
    except ImportError:  # pragma: no cover - the app's pinned library has them
        return NETWORK
    if isinstance(exc, LocalTokenNotFoundError):
        return NOT_SIGNED_IN
    if isinstance(exc, GatedRepoError):
        return LICENSE
    if isinstance(exc, RepositoryNotFoundError):
        return LICENSE
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return NOT_SIGNED_IN if status == 401 else LICENSE if status == 403 else NETWORK
    if isinstance(exc, PermissionError):
        return LICENSE
    if isinstance(exc, LookupError):
        return NOT_SIGNED_IN
    return NETWORK


class HubAccount:
    """The app's Hugging Face sign-in and access checks (see the module)."""

    def __init__(self, hub: HubLike | None = None) -> None:
        self._hub = hub if hub is not None else HubLibrary()

    def status(self) -> dict[str, Any]:
        """Signed in (and the account name) or not; ``error`` when Hugging Face could not be reached."""
        try:
            who = self._hub.whoami()
        except Exception as exc:  # noqa: BLE001 - said in fixed words
            kind = _kind(exc)
            _log.info("hugging face account: %s (%s)", kind, type(exc).__name__)
            return {"signed_in": False, "name": None, "tokens_url": TOKENS_URL,
                    "error": None if kind == NOT_SIGNED_IN else "Hugging Face could not be reached to check the sign-in."}  # fmt: skip
        return {"signed_in": True, "name": str(who.get("name") or "") or None, "tokens_url": TOKENS_URL, "error": None}

    def check_access(self, repos: Sequence[str]) -> dict[str, Any]:
        """Whether the stored sign-in can download ``repos`` (gated): ``state`` ok / not_signed_in / license / network,
        the account name and, per repository, whether its license is accepted."""
        repos = list(dict.fromkeys(repos))
        out: dict[str, Any] = {"state": OK, "name": None, "repos": [{"repo": r, "url": license_url(r), "accepted": None}
                                                                    for r in repos]}  # fmt: skip
        if not repos:
            return out
        try:
            who = self._hub.whoami()
        except Exception as exc:  # noqa: BLE001
            kind = _kind(exc)
            out["state"] = NOT_SIGNED_IN if kind in (NOT_SIGNED_IN, LICENSE) else NETWORK
            _log.info("hugging face access check: %s (%s)", out["state"], type(exc).__name__)
            return out
        out["name"] = str(who.get("name") or "") or None
        for item in out["repos"]:
            try:
                self._hub.auth_check(item["repo"])
                item["accepted"] = True
            except Exception as exc:  # noqa: BLE001
                kind = _kind(exc)
                if kind == NETWORK:
                    out["state"] = NETWORK
                    return out
                item["accepted"] = False
                if out["state"] == OK:
                    out["state"] = NOT_SIGNED_IN if kind == NOT_SIGNED_IN else LICENSE
        _log.info("hugging face access check: %s", out["state"])
        return out

    def sign_in(self, token: Any) -> dict[str, Any]:
        """Validate ``token`` with Hugging Face, then store it with the library's own login (raises
        :class:`SignInRejected` in fixed words)."""
        if not isinstance(token, str) or not token.strip() or len(token) > TOKEN_MAX or any(c.isspace() for c in token.strip()):
            raise SignInRejected("That is not a Hugging Face access token: paste the token as it is shown.")
        token = token.strip()
        try:
            self._hub.whoami(token=token)
        except Exception as exc:  # noqa: BLE001 - never the library's text (it could echo the request)
            kind = _kind(exc)
            _log.info("hugging face sign-in refused (%s)", type(exc).__name__)
            if kind == NETWORK:
                raise SignInRejected("Hugging Face could not be reached: try again when the connection works.") from None
            raise SignInRejected("Hugging Face did not accept that token: check it and try again.") from None
        try:
            self._hub.login(token)
        except Exception as exc:  # noqa: BLE001
            _log.warning("hugging face sign-in could not be stored (%s)", type(exc).__name__)
            raise SignInRejected("The token is valid, but it could not be stored on this PC.") from None
        _log.info("hugging face: signed in")
        return self.status()

    def sign_out(self) -> dict[str, Any]:
        try:
            self._hub.logout()
        except Exception as exc:  # noqa: BLE001 - not signed in: nothing to remove
            _log.info("hugging face sign-out: %s", type(exc).__name__)
        return self.status()
