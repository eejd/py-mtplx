"""The import-frozen runtime gates follow the env the server stamps."""

from __future__ import annotations

import os

import pytest

from mtplx import generation, profiles, qwen4_block_verify, qwen4_draft_k20_prescatter, runtime_options

KEYS = (
    "MTPLX_QWEN4_OPDIET",
    "MTPLX_QWEN4_VERIFY_GLUE",
    "MTPLX_QWEN4_DRAFT_K20_PRESCATTER",
    "MTPLX_QWEN4_BLOCK_VERIFY",
)


@pytest.fixture
def clean_flags(monkeypatch):
    for key in KEYS + ("MTPLX_QWEN4_OPDIET_ITEMS", "MTPLX_QWEN4_VERIFY_GLUE_ITEMS"):
        monkeypatch.delenv(key, raising=False)
    yield
    runtime_options.refresh_env_flags({})


def test_refresh_reads_every_frozen_gate_from_the_given_env(clean_flags):
    armed = runtime_options.refresh_env_flags({key: "1" for key in KEYS})
    assert armed == {key: True for key in KEYS}
    assert runtime_options.qwen4_opdiet_enabled() is True
    assert runtime_options.qwen4_verify_glue_enabled() is True
    assert qwen4_block_verify.is_enabled() is True
    assert qwen4_draft_k20_prescatter.is_enabled() is True
    assert generation._QWEN4_BLOCK_VERIFY is True
    assert generation._QWEN4_DRAFT_K20_PRESCATTER is True

    disarmed = runtime_options.refresh_env_flags({})
    assert disarmed == {key: False for key in KEYS}
    assert qwen4_block_verify.is_enabled() is False
    assert generation._QWEN4_BLOCK_VERIFY is False


def test_apply_profile_env_refreshes_the_gates_it_just_wrote(clean_flags, monkeypatch):
    # apply_profile_env writes the WHOLE profile block into os.environ; the
    # cleanup below only knows the four gates, so the other 38 keys used to
    # stay exported for every later test file.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(profiles, "_profile_env_previous_state", {}, raising=False)
    profiles.apply_profile_env(
        "turbo", runtime_env_overrides={"MTPLX_QWEN4_BLOCK_VERIFY": "1", "MTPLX_QWEN4_OPDIET": "1"}
    )
    try:
        assert os.environ.get("MTPLX_QWEN4_BLOCK_VERIFY") == "1"
        assert qwen4_block_verify.is_enabled() is True
        assert generation._QWEN4_BLOCK_VERIFY is True
        assert runtime_options.qwen4_opdiet_enabled() is True
    finally:
        # apply_profile_env wrote these straight into os.environ; a
        # monkeypatch.delenv here would record that value and put it back at
        # teardown, leaking the gates into the next test file.
        for key in KEYS:
            os.environ.pop(key, None)
        runtime_options.refresh_env_flags({})


def test_a_test_mapping_does_not_touch_module_state(clean_flags):
    sink: dict[str, str] = {}
    profiles.apply_profile_env("turbo", environ=sink, runtime_env_overrides={"MTPLX_QWEN4_BLOCK_VERIFY": "1"})
    assert sink.get("MTPLX_QWEN4_BLOCK_VERIFY") == "1"
    assert qwen4_block_verify.is_enabled() is False


ITEM_KEYS = ("MTPLX_QWEN4_OPDIET_ITEMS", "MTPLX_QWEN4_VERIFY_GLUE_ITEMS")


def _live_gates() -> dict[str, bool]:
    return {
        "MTPLX_QWEN4_OPDIET": runtime_options.qwen4_opdiet_enabled(),
        "MTPLX_QWEN4_VERIFY_GLUE": runtime_options.qwen4_verify_glue_enabled(),
        "MTPLX_QWEN4_DRAFT_K20_PRESCATTER": qwen4_draft_k20_prescatter.is_enabled(),
        "MTPLX_QWEN4_BLOCK_VERIFY": qwen4_block_verify.is_enabled(),
    }


@pytest.mark.parametrize(
    "prior",
    [
        {},
        {key: "0" for key in KEYS},
        {key: "1" for key in KEYS} | {"MTPLX_QWEN4_OPDIET_ITEMS": "rope", "MTPLX_QWEN4_VERIFY_GLUE_ITEMS": "qsa_rope"},
    ],
    ids=["unset", "explicit-false", "enabled-with-items"],
)
def test_restore_refreshes_frozen_flags_from_restored_environment(clean_flags, monkeypatch, prior):
    for key, value in prior.items():
        monkeypatch.setenv(key, value)
    original_environ = dict(os.environ)
    try:
        runtime_options.refresh_env_flags()
        before = _live_gates()
        assert before == {key: prior.get(key) == "1" for key in KEYS}

        previous = profiles.apply_profile_env(
            "turbo", runtime_env_overrides={key: "1" for key in KEYS}
        )
        assert _live_gates() == {key: True for key in KEYS}
        assert generation._QWEN4_BLOCK_VERIFY is True
        assert generation._QWEN4_DRAFT_K20_PRESCATTER is True

        profiles.restore_profile_env(previous)

        assert _live_gates() == before
        assert generation._QWEN4_BLOCK_VERIFY is before["MTPLX_QWEN4_BLOCK_VERIFY"]
        assert generation._QWEN4_DRAFT_K20_PRESCATTER is before["MTPLX_QWEN4_DRAFT_K20_PRESCATTER"]
        for key in KEYS + ITEM_KEYS:
            assert os.environ.get(key) == prior.get(key)
    finally:
        # apply_profile_env wrote straight into os.environ; put it back exactly.
        for key in list(os.environ):
            if key not in original_environ:
                del os.environ[key]
        for key, value in original_environ.items():
            os.environ[key] = value
        runtime_options.refresh_env_flags()


def test_restore_into_a_mapping_does_not_touch_module_state(clean_flags):
    armed = runtime_options.refresh_env_flags({key: "1" for key in KEYS})
    assert armed == {key: True for key in KEYS}
    sink = {"MTPLX_QWEN4_BLOCK_VERIFY": "1", "UNRELATED": "x"}
    try:
        previous = profiles.apply_profile_env(
            "turbo", environ=sink, runtime_env_overrides={"MTPLX_QWEN4_BLOCK_VERIFY": "0"}
        )
        assert sink["MTPLX_QWEN4_BLOCK_VERIFY"] == "0"
        profiles.restore_profile_env(previous, environ=sink)
        assert sink["MTPLX_QWEN4_BLOCK_VERIFY"] == "1"
        assert sink["UNRELATED"] == "x"
        assert _live_gates() == {key: True for key in KEYS}
    finally:
        runtime_options.refresh_env_flags({})
