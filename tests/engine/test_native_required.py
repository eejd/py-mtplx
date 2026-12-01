"""A build that requires the native executor must have loaded it.

The engine test modules skip when the module is unavailable, which is right on
a machine without the build tools but turns a broken packaged build into a
quiet pass. ``MTPLX_REQUIRE_NATIVE=1`` (the setting release and distribution
builds use) makes the absence a failure here.
"""

import os

import pytest

from mtplx.engine import runtime


@pytest.mark.skipif(
    os.environ.get("MTPLX_REQUIRE_NATIVE") != "1",
    reason="MTPLX_REQUIRE_NATIVE is not set",
)
def test_the_native_engine_is_present_when_the_build_requires_it():
    assert runtime.available(), runtime.unavailable()
