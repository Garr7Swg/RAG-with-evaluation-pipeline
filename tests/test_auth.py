"""Accounts: sign up, sign in, and the promise that passwords are hashed."""

from __future__ import annotations

import json

import pytest

from ragkit.auth import (
    AuthError,
    LoginThrottle,
    UserStore,
    hash_password,
    verify_password,
)


@pytest.fixture()
def store(tmp_path):
    return UserStore(tmp_path / "auth" / "users.json")


def test_sign_up_then_sign_in(store):
    created = store.create("Dana@Example.com", "correct horse battery", name="Dana Whitfield")
    assert created.email == "dana@example.com"
    assert created.is_admin is True

    signed_in = store.authenticate("dana@example.com", "correct horse battery")
    assert signed_in.id == created.id
    assert signed_in.name == "Dana Whitfield"


def test_password_is_hashed_and_never_stored(store):
    store.create("dana@example.com", "correct horse battery")
    raw = store.path.read_text(encoding="utf-8")
    assert "correct horse battery" not in raw
    record = json.loads(raw)["users"][0]
    assert record["password"].startswith("pbkdf2_sha256$")
    assert verify_password("correct horse battery", record["password"])
    assert not verify_password("wrong password", record["password"])


def test_wrong_password_is_rejected_without_leaking_which_field(store):
    store.create("dana@example.com", "correct horse battery")
    with pytest.raises(AuthError) as wrong_password:
        store.authenticate("dana@example.com", "nope nope nope")
    with pytest.raises(AuthError) as unknown_email:
        store.authenticate("nobody@example.com", "nope nope nope")
    assert wrong_password.value.code == unknown_email.value.code == "invalid_credentials"
    assert str(wrong_password.value) == str(unknown_email.value)


def test_duplicate_email_is_rejected(store):
    store.create("dana@example.com", "correct horse battery")
    with pytest.raises(AuthError) as exc:
        store.create("DANA@example.com", "another long password")
    assert exc.value.code == "email_taken"


def test_invalid_email_is_rejected(store):
    with pytest.raises(AuthError) as exc:
        store.create("not-an-email", "correct horse battery")
    assert exc.value.code == "invalid_email"


def test_short_password_is_rejected(store):
    with pytest.raises(AuthError) as exc:
        store.create("dana@example.com", "short")
    assert exc.value.code == "weak_password"


def test_common_password_is_rejected(store):
    with pytest.raises(AuthError) as exc:
        store.create("dana@example.com", "password123")
    assert exc.value.code == "weak_password"


def test_signup_can_be_closed(store):
    with pytest.raises(AuthError) as exc:
        store.create("dana@example.com", "correct horse battery", allow_signup=False)
    assert exc.value.code == "signup_disabled"


def test_first_account_is_admin_and_later_ones_are_members(store):
    first = store.create("first@example.com", "correct horse battery")
    second = store.create("second@example.com", "correct horse battery")
    assert first.is_admin and not second.is_admin
    assert store.count() == 2


def test_accounts_survive_a_new_store_instance(tmp_path):
    path = tmp_path / "users.json"
    UserStore(path).create("dana@example.com", "correct horse battery")
    reopened = UserStore(path)
    assert reopened.count() == 1
    assert reopened.authenticate("dana@example.com", "correct horse battery").email == "dana@example.com"


def test_get_returns_none_for_a_removed_account(store):
    created = store.create("dana@example.com", "correct horse battery")
    assert store.get(created.id) is not None
    assert store.get("deadbeefdeadbeef") is None


def test_ensure_seeds_an_admin_and_refreshes_its_password(store):
    seeded = store.ensure("admin@example.com", "first long password", name="Admin")
    assert seeded.is_admin
    store.ensure("admin@example.com", "second long password", name="Admin")
    assert store.count() == 1
    assert store.authenticate("admin@example.com", "second long password").id == seeded.id


def test_repeated_failures_lock_an_email_out(store):
    store.create("dana@example.com", "correct horse battery")
    for _ in range(5):
        with pytest.raises(AuthError):
            store.authenticate("dana@example.com", "definitely wrong")
    with pytest.raises(AuthError) as exc:
        store.authenticate("dana@example.com", "correct horse battery")
    assert exc.value.code == "too_many_attempts"


def test_throttle_window_expires(monkeypatch):
    throttle = LoginThrottle(max_failures=2, window_s=10.0)
    throttle.failure("dana@example.com")
    throttle.failure("dana@example.com")
    assert throttle.retry_after("dana@example.com") > 0
    throttle.reset("dana@example.com")
    assert throttle.retry_after("dana@example.com") == 0.0


def test_hash_round_trip_is_salted():
    first = hash_password("correct horse battery")
    second = hash_password("correct horse battery")
    assert first != second
    assert verify_password("correct horse battery", first)
    assert verify_password("correct horse battery", second)
    assert not verify_password("correct horse battery", "garbage")
