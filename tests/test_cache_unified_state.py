"""The installed mlx-lm cache state layout (unified state, no ``meta_state``).

``RotatingKVCache.state`` is ``(keys, values, offset, keep, max_size, _idx)``,
``KVCache.state`` ``(keys, values, offset)`` and ``ArraysCache.state``
``(cache, left_padding, lengths)``. These tests drive the real classes.
"""

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

from mtplx.cache_state import (
    CacheSnapshot,
    IncompatibleCacheState,
    OwnedRecurrentStateCache,
    detach_recurrent_cache_state,
    install_owned_recurrent_state_cache,
    restore_cache,
    restore_untrimmable_cache_masked,
    snapshot_cache,
    snapshot_cache_lazy_hybrid,
    snapshot_untrimmable_cache,
    validate_cache_snapshot,
)
from mtplx.models.inkling.cache import WindowCache


def _rows(start, count, heads=1, dim=2):
    base = mx.arange(start, start + count, dtype=mx.float32).reshape(1, 1, count, 1)
    return mx.broadcast_to(base, (1, heads, count, dim))


def _window(max_size=4, keep=0):
    return WindowCache(max_size, keep=keep)


def _feed(cache, start, count):
    keys = _rows(start, count)
    cache.update_and_fetch(keys, keys + 1000)


def _same(a, b):
    return bool(mx.array_equal(a, b).item())


def test_window_cache_has_no_split_meta_state_and_exposes_unified_state():
    cache = _window()
    assert not hasattr(cache, "meta_state")
    assert not hasattr(cache, "requires_restore_meta")
    keys, values, offset, keep, max_size, idx = cache.state
    assert (keys, values, offset, keep, max_size, idx) == (None, None, 0, 0, 4, 0)


def test_window_cache_state_is_the_trailing_window_with_clamped_cursor():
    cache = _window(max_size=4, keep=1)
    _feed(cache, 0, 9)  # a multi-token read longer than the window
    keys, values, offset, keep, max_size, idx = cache.state
    assert keys.shape[2] <= max_size
    assert (offset, keep, max_size) == (9, 1, 4)
    assert idx <= max_size
    assert _same(values, keys + 1000)


def test_window_cache_snapshot_advance_restore_continue_wraparound():
    reference = _window()
    _feed(reference, 0, 6)  # wrapped: more rows than the window
    snapshot = snapshot_cache([reference])
    live = _window()
    live.state = reference.state  # the inherited unified setter
    _feed(live, 6, 1)
    advanced = live.state
    # Roll back to the snapshot and continue with the same row: bitwise equal.
    restore_cache([live], snapshot)
    assert live.offset == 6
    _feed(live, 6, 1)
    for got, want in zip(live.state[:2], advanced[:2]):
        assert _same(got, want)
    assert live.state[2:] == advanced[2:]


def test_window_cache_snapshot_is_not_aliased_to_later_writes():
    cache = _window()
    _feed(cache, 0, 3)
    snapshot = snapshot_cache([cache])
    before = snapshot.states[0][0]
    expect = mx.array(before)
    _feed(cache, 3, 1)
    mx.eval(cache.state[0])
    assert _same(snapshot.states[0][0], expect)


def test_lazy_hybrid_snapshot_of_window_cache_does_not_alias_later_writes():
    cache = _window()
    _feed(cache, 0, 3)
    snapshot = snapshot_cache_lazy_hybrid([cache])
    expect = mx.array(snapshot.states[0][0] + 0)
    _feed(cache, 3, 1)
    mx.eval(cache.state[0])
    assert _same(snapshot.states[0][0], expect)


def test_empty_caches_snapshot_and_restore():
    caches = [_window(), KVCache(), ArraysCache(size=2)]
    snapshot = snapshot_cache(caches)
    restore_cache(caches, snapshot)
    assert caches[0].keys is None and caches[1].keys is None
    assert caches[2].cache == [None, None]


def _arrays_cache(rows=2):
    cache = ArraysCache(size=2, left_padding=[1, 0][:rows])
    cache[0] = mx.ones((rows, 3, 4))
    cache[1] = mx.ones((rows, 2, 2, 2))
    cache.lengths = mx.array([5, 4][:rows])
    return cache


def test_arrays_cache_snapshot_keeps_padding_and_lengths_and_leaf_list_identity():
    cache = _arrays_cache()
    leaf_list = cache.cache
    snapshot = snapshot_cache([cache])
    assert len(snapshot.states[0]) == 3
    cache[0] = cache[0] + 5
    cache.left_padding = mx.array([9, 9])
    cache.lengths = mx.array([0, 0])
    restore_cache([cache], snapshot)
    assert cache.cache is leaf_list
    assert _same(cache[0], mx.ones((2, 3, 4)))
    assert cache.left_padding.tolist() == [1, 0]
    assert cache.lengths.tolist() == [5, 4]


def test_owned_recurrent_cache_takes_the_two_recurrent_leaves_from_arrays_cache():
    stock = _arrays_cache()
    owned = OwnedRecurrentStateCache.from_cache(stock)
    assert len(owned.cache) == 2
    assert _same(owned.cache[0], stock.cache[0])
    assert owned.left_padding is stock.left_padding
    assert owned.lengths is stock.lengths
    cache = [stock, KVCache()]
    stats = install_owned_recurrent_state_cache(cache)
    assert stats["entries"] == 1
    assert isinstance(cache[0], OwnedRecurrentStateCache)
    assert isinstance(cache[1], KVCache)


def test_detach_recurrent_cache_state_reaches_arrays_cache_leaves():
    stock = _arrays_cache()
    stats = detach_recurrent_cache_state(
        [stock], components={"conv", "gdn"}, mode="contiguous_eval"
    )
    assert stats["arrays"] == 2 and stats["entries"] == 1


def test_masked_restore_reverts_only_selected_rows_of_an_arrays_cache():
    cache = _arrays_cache()
    snapshot = snapshot_untrimmable_cache([cache])
    cache[0] = cache[0] + 3
    restore_untrimmable_cache_masked([cache], snapshot, [True, False])
    assert _same(cache[0][0], mx.ones((3, 4)))
    assert _same(cache[0][1], mx.ones((3, 4)) + 3)


def _old_window_snapshot():
    """A snapshot as the previous layout stored a window cache: two arrays + split meta."""
    rows = _rows(0, 3)
    return CacheSnapshot(
        states=((rows, rows + 1000),),
        meta_states=(("0", "4", "3", "3"),),
    )


def test_old_two_array_window_snapshot_is_rejected_before_anything_changes():
    cache = _window()
    _feed(cache, 0, 2)
    before = [mx.array(cache.state[0]), mx.array(cache.state[1])]
    offset = cache.offset
    with pytest.raises(IncompatibleCacheState):
        validate_cache_snapshot([cache], _old_window_snapshot())
    with pytest.raises(IncompatibleCacheState):
        restore_cache([cache], _old_window_snapshot())
    assert cache.offset == offset
    assert _same(cache.state[0], before[0]) and _same(cache.state[1], before[1])
    assert not hasattr(cache, "meta_state")


def test_validation_checks_each_stock_layout_and_leaves_owned_classes_alone():
    kv = KVCache()
    rotating = RotatingKVCache(max_size=4)
    arrays = ArraysCache(size=2)
    good = snapshot_cache([kv, rotating, arrays])
    validate_cache_snapshot([kv, rotating, arrays], good)
    bad_kv = CacheSnapshot(states=((None, None),), meta_states=(None,))
    with pytest.raises(IncompatibleCacheState):
        validate_cache_snapshot([kv], bad_kv)
    bad_arrays = CacheSnapshot(states=(([None, None],),), meta_states=(None,))
    with pytest.raises(IncompatibleCacheState):
        validate_cache_snapshot([arrays], bad_arrays)
    # A MTPLX-owned split-state class is not validated against a stock layout.
    owned = OwnedRecurrentStateCache(size=2)
    validate_cache_snapshot([owned], snapshot_cache([owned]))
