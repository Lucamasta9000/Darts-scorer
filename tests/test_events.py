import threading

import pytest

from oche.events import SnapshotStore, StateBroadcaster


def test_broadcaster_delivers_monotonic_seq_and_coalesces_full_subscriber_queue():
    b = StateBroadcaster(max_clients=4, queue_size=2)
    q = b.subscribe()
    assert q is not None
    assert b.client_count == 1

    b.publish("state", {"v": 1})
    b.publish("state", {"v": 2})
    b.publish("state", {"v": 3})  # oldest evicted

    msg1 = q.get_nowait()
    msg2 = q.get_nowait()
    assert msg1 is not None and msg2 is not None
    assert msg1["seq"] < msg2["seq"]
    assert msg2["payload"] == {"v": 3}

    b.unsubscribe(q)
    assert b.client_count == 0


def test_broadcaster_enforces_max_clients_and_shutdown_wakes_subscribers():
    ev = threading.Event()
    b = StateBroadcaster(shutdown_event=ev, max_clients=2, queue_size=4)
    q1 = b.subscribe()
    q2 = b.subscribe()
    q3 = b.subscribe()
    assert q1 is not None and q2 is not None
    assert q3 is None
    assert b.client_count == 2

    received = {}

    def waiter():
        received["val"] = q1.get(timeout=2.0)

    t = threading.Thread(target=waiter)
    t.start()
    b.shutdown()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert received["val"] is None
    assert ev.is_set() is True


def test_snapshot_store_retains_current_and_one_previous_turn_and_prunes_older_turns():
    store = SnapshotStore()
    store.put(1, b"jpg1", 640, 480, 10.0, 20.0)
    store.put(2, b"jpg2", 640, 480, 30.0, 40.0)
    store.on_turn_committed([1, 2])
    # Previous turn kept for accidental-advance undo
    assert store.has(1) is True
    assert store.has(2) is True

    store.put(3, b"jpg3", 640, 480, 50.0, 60.0)
    store.on_turn_committed([3])
    # Turn 1 pruned; Turn 2 retained
    assert store.has(1) is False
    assert store.has(2) is False
    assert store.has(3) is True
    assert store.size == 1

    store.put(4, b"jpg4", 640, 480, 70.0, 80.0)
    store.on_turn_committed([4])
    assert store.has(3) is False
    assert store.has(4) is True
    assert store.size == 1


def test_snapshot_store_updates_coordinates_and_clears_on_remove_or_new_game():
    store = SnapshotStore()
    store.put(10, b"abc", 640, 480, 100.0, 200.0)
    store.update_point(10, 150.0, 250.0)
    snap = store.get(10)
    assert snap is not None
    assert snap.px == 150.0 and snap.py == 250.0
    assert snap.width == 640 and snap.height == 480

    store.remove(10)
    assert store.get(10) is None
    assert store.size == 0

    store.put(11, b"def", 640, 480, 1.0, 2.0)
    store.on_turn_committed([11])
    store.clear()
    assert store.size == 0
    assert store.has(11) is False
