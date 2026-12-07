"""Accounts for the console: sign up, sign in, sign out.

One JSON file, PBKDF2-SHA256 password hashes, no identity provider, no cookie
domain and no third-party auth library. That is deliberate: the same code
authenticates you on ``localhost`` and on Streamlit Community Cloud, where a
reverse proxy or an OAuth callback URL is not available to a free-tier app.

Nothing is read from the browser except the email and password typed into the
form. The signed-in identity lives in the Streamlit session; the password itself
is never stored, logged or rendered.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ALGORITHM = "pbkdf2_sha256"
ITERATIONS = 240_000
MIN_ITERATIONS = 100_000
MIN_PASSWORD = 8
MAX_PASSWORD = 256
MAX_EMAIL = 190
MAX_NAME = 60

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]{1,190}\.[A-Za-z]{2,24}$")
_COMMON_PASSWORDS = frozenset(
    {
        "password",
        "password1",
        "password123",
        "12345678",
        "123456789",
        "qwerty123",
        "letmein1",
        "iloveyou1",
        "admin123",
        "changeme",
        "welcome1",
        "abc12345",
    }
)


class AuthError(Exception):
    """A failed sign-up or sign-in with a code the UI can branch on."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


@dataclass(frozen=True)
class User:
    """A signed-in account. Contains no password material."""

    id: str
    email: str
    name: str = ""
    role: str = "member"
    created_at: str = ""
    avatar_url: str | None = None

    @property
    def display_name(self) -> str:
        return self.name or self.email.split("@")[0]

    @property
    def initials(self) -> str:
        parts = [p for p in re.split(r"[\s._\-]+", self.display_name) if p]
        return "".join(p[0].upper() for p in parts[:2]) or "?"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


# --------------------------------------------------------------------- hashing
def hash_password(password: str, *, iterations: int = ITERATIONS, salt: bytes | None = None) -> str:
    """Return ``pbkdf2_sha256$iterations$salt$hash`` (base64 salt and digest)."""
    salt = salt or secrets.token_bytes(16)
    rounds = max(MIN_ITERATIONS, int(iterations))
    digest = hashlib.pbkdf2_hmac("sha256", (password or "").encode("utf-8"), salt, rounds)
    return "$".join(
        (
            ALGORITHM,
            str(rounds),
            base64.b64encode(salt).decode("ascii"),
            base64.b64encode(digest).decode("ascii"),
        )
    )


def verify_password(password: str, encoded: str) -> bool:
    """Constant-time check of a password against a stored hash."""
    try:
        algorithm, rounds_text, salt_text, digest_text = (encoded or "").split("$")
        if algorithm != ALGORITHM:
            return False
        rounds = int(rounds_text)
        salt = base64.b64decode(salt_text, validate=True)
        expected = base64.b64decode(digest_text, validate=True)
    except (ValueError, TypeError):
        return False
    if rounds < MIN_ITERATIONS or rounds > 5_000_000 or not salt or not expected:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", (password or "").encode("utf-8"), salt, rounds)
    return hmac.compare_digest(digest, expected)


# A real hash to compare against when the email is unknown, so a missing account
# and a wrong password take the same time to reject.
_DUMMY_HASH = hash_password("not-a-real-account-password")


# ------------------------------------------------------------------ validation
def normalise_email(raw: str) -> str:
    email = (raw or "").strip().lower()
    if len(email) > MAX_EMAIL or not _EMAIL_RE.match(email):
        raise AuthError("invalid_email", "Enter a valid email address, like you@example.com.")
    return email


def validate_password(password: str, *, email: str = "", minimum: int = MIN_PASSWORD) -> None:
    if not isinstance(password, str) or not password.strip():
        raise AuthError("weak_password", "Choose a password.")
    if len(password) < minimum:
        raise AuthError("weak_password", f"Use at least {minimum} characters.")
    if len(password) > MAX_PASSWORD:
        raise AuthError("weak_password", f"Keep the password under {MAX_PASSWORD} characters.")
    if password.lower() in _COMMON_PASSWORDS:
        raise AuthError("weak_password", "That password is too common. Choose another one.")
    if email and password.lower() == email.lower():
        raise AuthError("weak_password", "The password cannot be your email address.")


def clean_name(raw: str, email: str = "") -> str:
    text = "".join(ch for ch in (raw or "") if ch.isprintable()).strip()
    if not text:
        text = email.split("@")[0].replace(".", " ").replace("_", " ").title()
    return text[:MAX_NAME]


# -------------------------------------------------------------------- throttle
class LoginThrottle:
    """In-process brute-force brake: N failures per email, then a cooldown."""

    def __init__(self, max_failures: int = 5, window_s: float = 300.0) -> None:
        self.max_failures = max_failures
        self.window_s = window_s
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> list[float]:
        stamps = [stamp for stamp in self._failures.get(key, []) if now - stamp < self.window_s]
        if stamps:
            self._failures[key] = stamps
        else:
            self._failures.pop(key, None)
        return stamps

    def retry_after(self, key: str) -> float:
        with self._lock:
            now = time.monotonic()
            stamps = self._recent(key, now)
            if len(stamps) < self.max_failures:
                return 0.0
            return max(0.0, self.window_s - (now - stamps[0]))

    def failure(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            self._recent(key, now)
            self._failures.setdefault(key, []).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


# ----------------------------------------------------------------------- store
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _to_user(row: dict) -> User:
    return User(
        id=str(row.get("id", "")),
        email=str(row.get("email", "")),
        name=str(row.get("name", "")),
        role=str(row.get("role", "member")),
        created_at=str(row.get("created_at", "")),
    )


class UserStore:
    """Accounts in one JSON file, safe for the single process Streamlit runs."""

    def __init__(self, path: str | Path, *, min_password: int = MIN_PASSWORD) -> None:
        self.path = Path(path)
        self.min_password = max(MIN_PASSWORD, int(min_password))
        self.throttle = LoginThrottle()
        self._lock = threading.RLock()

    # -- file -----------------------------------------------------------------
    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AuthError(
                "store_error",
                "The account store could not be read. Check storage/auth/users.json.",
            ) from exc
        rows = payload.get("users") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise AuthError("store_error", "The account store is not in the expected format.")
        return [row for row in rows if isinstance(row, dict)]

    def _write(self, rows: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        payload = {"version": 1, "users": rows}
        try:
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:  # Windows: mode bits are advisory
                pass
            os.replace(tmp, self.path)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            raise AuthError(
                "store_error",
                "The account could not be saved. On a hosted app the filesystem may be read-only.",
            ) from exc

    # -- queries --------------------------------------------------------------
    def users(self) -> list[User]:
        with self._lock:
            return [_to_user(row) for row in self._read()]

    def count(self) -> int:
        return len(self.users())

    def get(self, user_id: str) -> User | None:
        wanted = (user_id or "").strip()
        if not wanted:
            return None
        for user in self.users():
            if hmac.compare_digest(user.id, wanted):
                return user
        return None

    # -- mutation -------------------------------------------------------------
    def _new_row(self, email: str, password: str, name: str, role: str) -> dict:
        return {
            "id": secrets.token_hex(8),
            "email": email,
            "name": clean_name(name, email),
            "role": role,
            "created_at": _now(),
            "password": hash_password(password),
        }

    def create(
        self,
        email: str,
        password: str,
        name: str = "",
        *,
        role: str | None = None,
        allow_signup: bool = True,
    ) -> User:
        """Register an account. The first one is the workspace admin."""
        if not allow_signup:
            raise AuthError("signup_disabled", "Sign-up is closed. Ask the workspace admin for an account.")
        email = normalise_email(email)
        validate_password(password, email=email, minimum=self.min_password)
        with self._lock:
            rows = self._read()
            if any(str(row.get("email", "")) == email for row in rows):
                raise AuthError(
                    "email_taken", "An account with that email already exists. Sign in instead."
                )
            row = self._new_row(email, password, name, role or ("admin" if not rows else "member"))
            rows.append(row)
            self._write(rows)
        return _to_user(row)

    def ensure(self, email: str, password: str, name: str = "", *, role: str = "admin") -> User:
        """Create an account, or refresh its password and role (seeded admin)."""
        email = normalise_email(email)
        validate_password(password, email=email, minimum=self.min_password)
        with self._lock:
            rows = self._read()
            for row in rows:
                if str(row.get("email", "")) != email:
                    continue
                if not verify_password(password, str(row.get("password", ""))):
                    row["password"] = hash_password(password)
                row["role"] = role
                if (name or "").strip():
                    row["name"] = clean_name(name, email)
                self._write(rows)
                return _to_user(row)
            row = self._new_row(email, password, name, role)
            rows.append(row)
            self._write(rows)
            return _to_user(row)

    def authenticate(self, email: str, password: str) -> User:
        """Check a credential and return the account, or raise ``AuthError``."""
        key = (email or "").strip().lower()
        wait = self.throttle.retry_after(key)
        if wait > 0:
            raise AuthError(
                "too_many_attempts",
                f"Too many failed attempts. Try again in {int(wait) + 1} seconds.",
            )
        try:
            user = self._authenticate(email, password)
        except AuthError:
            self.throttle.failure(key)
            raise
        self.throttle.reset(key)
        return user

    def _authenticate(self, email: str, password: str) -> User:
        try:
            wanted = normalise_email(email)
        except AuthError:
            verify_password(password, _DUMMY_HASH)
            raise AuthError("invalid_credentials", "Email or password is incorrect.") from None
        with self._lock:
            rows = self._read()
        for row in rows:
            if str(row.get("email", "")) != wanted:
                continue
            if verify_password(password, str(row.get("password", ""))):
                return _to_user(row)
            break
        verify_password(password, _DUMMY_HASH)  # equalise timing for unknown emails
        raise AuthError("invalid_credentials", "Email or password is incorrect.")


@lru_cache(maxsize=8)
def get_store(path: str | Path = "storage/auth/users.json", min_password: int = MIN_PASSWORD) -> UserStore:
    """One store per path per process (Streamlit reruns the script constantly)."""
    return UserStore(path, min_password=min_password)
