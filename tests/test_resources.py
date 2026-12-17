"""Tests for cancelling pending resource requests.

`cancel_get` is what makes reneging possible - an entity that gives up waiting
must take its request out of the queue, or it will be handed a resource long
after it has left, and the entity behind it will be starved.

The wider behaviour of these classes is covered by the equivalence tests in
test_against_core_simpy.py, which check they produce the same event logs as
plain simpy resources.
"""

import warnings

import pytest
import simpy

from vidigi.resources import VidigiPriorityStore, VidigiStore


@pytest.fixture(params=[VidigiStore, VidigiPriorityStore])
def store_class(request):
    """Both store types expose the same cancel_get contract."""
    return request.param


def pending_queue(store):
    """The queue of unfulfilled get requests, wherever the class keeps it."""
    if isinstance(store, VidigiStore):
        return store.store.get_queue
    return store.get_queue


def test_cancel_get_removes_the_request_from_the_queue(store_class):
    """Regression test for VidigiStore, which looked for `get_queue` on itself.

    VidigiStore wraps a simpy.Store rather than subclassing it, so the queue
    lives on the wrapped store. The lookup raised AttributeError, which the
    method's `except ValueError` did not catch - so cancel_get could not work
    at all on that class.
    """
    env = simpy.Environment()
    store = store_class(env, num_resources=1)

    # Take the only resource, so the next request has to queue.
    store.get_direct()
    env.run(until=1)
    pending = store.get_direct()
    env.run(until=2)

    assert len(pending_queue(store)) == 1

    store.cancel_get(pending)

    assert len(pending_queue(store)) == 0


def test_cancel_get_on_an_already_fulfilled_request_is_a_no_op(store_class):
    """The request may be served in the gap between timing out and cancelling."""
    env = simpy.Environment()
    store = store_class(env, num_resources=1)

    fulfilled = store.get_direct()
    env.run(until=1)

    assert fulfilled.triggered

    # Must not raise.
    store.cancel_get(fulfilled)


def test_cancel_get_leaves_other_requests_queued(store_class):
    """Cancelling one waiter must not disturb the others."""
    env = simpy.Environment()
    store = store_class(env, num_resources=1)

    store.get_direct()
    env.run(until=1)
    first_waiter = store.get_direct()
    second_waiter = store.get_direct()
    env.run(until=2)

    store.cancel_get(first_waiter)

    assert len(pending_queue(store)) == 1
    assert second_waiter in pending_queue(store)


def test_cancelled_request_does_not_consume_a_returned_resource(store_class):
    """A cancelled waiter must not be handed a resource after it has gone.

    This is the behaviour reneging depends on: the resource should go to the
    entity still waiting, not to the one that left.
    """
    env = simpy.Environment()
    store = store_class(env, num_resources=1)

    held = store.get_direct()
    env.run(until=1)
    renegers_request = store.get_direct()
    still_waiting = store.get_direct()
    env.run(until=2)

    store.cancel_get(renegers_request)

    # The holder finishes and returns the resource.
    store.put(held.value)
    env.run(until=3)

    assert not renegers_request.triggered
    assert still_waiting.triggered


def test_reneging_end_to_end(store_class):
    """A patient who waits too long leaves, and does not block the queue."""
    env = simpy.Environment()
    store = store_class(env, num_resources=1)
    outcomes = []

    def patient(name, patience, service_time):
        request = store.get_direct()
        result = yield request | env.timeout(patience)

        if request in result:
            outcomes.append((name, "served", env.now))
            yield env.timeout(service_time)
            store.put(request.value)
        else:
            store.cancel_get(request)
            outcomes.append((name, "reneged", env.now))

    # First patient is served immediately at t=0 and holds the resource for 10.
    env.process(patient("A", patience=100, service_time=10))
    # Second runs out of patience at t=2, well before A finishes.
    env.process(patient("B", patience=2, service_time=1))
    # Third is patient enough to outlast A, and is served at t=10 - which only
    # happens if B's cancelled request did not swallow the returned resource.
    env.process(patient("C", patience=100, service_time=1))
    env.run()

    assert outcomes == [
        ("A", "served", 0),
        ("B", "reneged", 2),
        # C is served the moment A returns the resource. If B's cancelled
        # request were still queued it would take this handover instead, and C
        # would never be served at all.
        ("C", "served", 10),
    ]


# MARK: grant and renege on the same instant
#
# `yield req | env.timeout(patience)` followed by `cancel_get(req)` when `req not in
# result`. If the unit is granted in the same simulated instant the timeout fires, the get
# event is *triggered* (item in `.value`, already out of the queue) but not yet
# *processed*, so the entity sees `req not in result` and the unit used to be lost for
# good: `cancel_get` found nothing to remove and ignored it.
#
# Which process-creation order produces the same-instant tie differs between the two
# stores (they schedule a release's hand-off to a waiter differently), so the helper
# below picks it per class. Each test asserts the race was really hit - if a change to
# event ordering stopped the scenario reaching it, the test must fail rather than pass
# vacuously.


def _run_race(store_class, store_kwargs=None, *, hand_return_first=False, use_cm=False):
    """1-unit pool, held 0-5; a reneger with patience 5 gives up exactly as it is released.

    Returns (env, store, state) where state["race_hit"] records whether the get was
    already granted when the reneger gave up.
    """
    env = simpy.Environment()
    store = store_class(env, num_resources=1, label="bed", **(store_kwargs or {}))
    state = {"race_hit": None}

    def holder():
        item = yield store.get_direct(entity_id="holder")
        yield env.timeout(5)
        store.put(item, entity_id="holder")

    def reneger():
        yield env.timeout(0)
        if use_cm:
            with store.request(entity_id="reneger") as req:
                result = yield req | env.timeout(5)
                if req not in result:
                    state["race_hit"] = req.triggered
                    store.cancel_get(req)
        else:
            req = store.get_direct(entity_id="reneger")
            result = yield req | env.timeout(5)
            if req not in result:
                state["race_hit"] = req.triggered
                if hand_return_first:
                    store.put(req.value)
                store.cancel_get(req)

    # VidigiStore ties when the holder is created first, VidigiPriorityStore when the
    # reneger is (verified by scratch run).
    procs = [holder, reneger] if store_class is VidigiStore else [reneger, holder]
    for proc in procs:
        env.process(proc())
    env.run()
    return env, store, state


@pytest.mark.parametrize("use_cm", [False, True], ids=["get_direct", "request_cm"])
def test_grant_and_cancel_on_the_same_instant_returns_the_unit(store_class, use_cm):
    """Previously the unit was lost for good: the pool ended with 0 units and count == 1."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # also: no spurious "never awaited" warning
        _, store, state = _run_race(store_class, use_cm=use_cm)

    assert state["race_hit"] is True
    assert len(store.items) == 1
    assert store.count == 0


def test_same_instant_renege_does_not_starve_the_next_entity(store_class):
    """End to end: a later entity is still served after the same-instant renege."""
    env = simpy.Environment()
    store = store_class(env, num_resources=1, label="bed")
    outcomes = []

    def holder():
        item = yield store.get_direct()
        yield env.timeout(5)
        store.put(item)

    def reneger():
        yield env.timeout(0)
        req = store.get_direct()
        result = yield req | env.timeout(5)
        outcomes.append(("reneger", "served" if req in result else "reneged", env.now))
        if req not in result:
            store.cancel_get(req)

    def latecomer():
        yield env.timeout(6)
        item = yield store.get_direct()
        outcomes.append(("latecomer", "served", env.now))
        store.put(item)

    procs = [holder, reneger] if store_class is VidigiStore else [reneger, holder]
    for proc in procs + [latecomer]:
        env.process(proc())
    env.run()

    # Whole outcome list, not a sample. The latecomer is served at 6: before the fix the
    # pool was empty, so it waited forever and never appeared here.
    assert outcomes == [("reneger", "reneged", 5), ("latecomer", "served", 6)]


@pytest.mark.parametrize("use_cm", [False, True], ids=["get_direct", "request_cm"])
def test_same_instant_renege_logs_no_phantom_resource_use(store_class, use_cm):
    """The reneger must have no row: no start for a unit it never held, so no unmatched row."""
    from vidigi.logging import EventLogger

    env = simpy.Environment()
    logger = EventLogger(env=env, run_number=1)
    # Built by hand rather than via _run_race, which does not take a logger.
    store = store_class(env, num_resources=1, label="bed", logger=logger)

    def holder():
        item = yield store.get_direct(entity_id="holder")
        yield env.timeout(5)
        store.put(item, entity_id="holder")

    def reneger():
        yield env.timeout(0)
        if use_cm:
            with store.request(entity_id="reneger") as req:
                result = yield req | env.timeout(5)
                if req not in result:
                    store.cancel_get(req)
        else:
            req = store.get_direct(entity_id="reneger")
            result = yield req | env.timeout(5)
            if req not in result:
                store.cancel_get(req)

    procs = [holder, reneger] if store_class is VidigiStore else [reneger, holder]
    for proc in procs:
        env.process(proc())
    env.run()

    assert [(e["event_type"], e["entity_id"], e["time"]) for e in logger.get_log()] == [
        ("resource_use", "holder", 0.0),
        ("resource_use_end", "holder", 5.0),
    ]


def test_cancel_after_returning_the_unit_by_hand_raises_not_duplicates(store_class):
    """Migration hazard: code that worked around the leak by `put(req.value)` itself.

    Returning the unit by hand and then cancelling would hand the same unit back twice.
    The existing over-capacity guard turns that into a legible ValueError rather than a
    silently grown pool.
    """
    with pytest.raises(ValueError, match="strict_capacity"):
        _run_race(store_class, hand_return_first=True)


def test_context_manager_renege_without_race_has_no_false_never_awaited_warning(
    store_class,
):
    """`with request(): ... cancel_get(req)` used to warn 'never awaited' and re-release."""
    env = simpy.Environment()
    store = store_class(env, num_resources=1, label="bed")

    def holder():
        item = yield store.get_direct()
        yield env.timeout(10)
        store.put(item)

    def reneger():
        yield env.timeout(1)
        with store.request() as req:
            result = yield req | env.timeout(2)
            if req not in result:
                store.cancel_get(req)

    env.process(holder())
    env.process(reneger())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env.run()

    assert len(store.items) == 1
    assert store.count == 0
    assert store.n_waiting == 0


# MARK: pinned: same-instant release vs patience timeout (pending_fixes.md #8)


def _tie_outcomes(make_store, *, native):
    """3 entities, 1 unit: entity 2 waits from t=2 with patience 1 (expires t=3), and the
    holder (entity 1) releases at exactly t=3. Returns the sorted (time, entity, outcome)."""
    env = simpy.Environment()
    store = make_store(env)
    log = []

    def entity(i, arrive, patience, hold):
        yield env.timeout(arrive)
        req = store.request() if native else store.get_direct()
        result = yield req | env.timeout(patience)
        if req not in result:
            if native:
                req.cancel()
            else:
                store.cancel_get(req)
            log.append((env.now, i, "renege"))
            return
        log.append((env.now, i, "start"))
        yield env.timeout(hold)
        log.append((env.now, i, "end"))
        if native:
            store.release(req)
        else:
            store.put(result[req])

    for i, spec in enumerate([(0, 3, 1), (1, 2, 2), (2, 1, 3)]):
        env.process(entity(i, *spec))
    env.run()
    return sorted(log)


def test_priority_store_serves_a_waiter_whose_patience_expires_as_the_unit_is_released():
    """PINNED CURRENT BEHAVIOUR, NOT A VERIFIED EXPECTATION - see pending_fixes.md #8.

    `VidigiPriorityStore` hands a released unit straight to the waiting get, so the waiter
    is served even though its patience timeout falls on the same instant. `simpy.Resource`,
    `simpy.PriorityResource` and `VidigiStore` all let it renege instead. Which is right is
    undecided and changing it alters results for existing models, so this asserts what
    happens today. Update it alongside any decision.
    """
    served = [
        (0, 0, "start"),
        (1, 0, "end"),
        (1, 1, "start"),
        (3, 1, "end"),
        (3, 2, "start"),
        (6, 2, "end"),
    ]
    reneged = [
        (0, 0, "start"),
        (1, 0, "end"),
        (1, 1, "start"),
        (3, 1, "end"),
        (3, 2, "renege"),
    ]

    def vidigi(cls):
        return lambda env: cls(env, num_resources=1, label="bed")

    assert _tie_outcomes(vidigi(VidigiPriorityStore), native=False) == served
    # The three that agree with each other - the reference the priority store diverges from.
    assert _tie_outcomes(vidigi(VidigiStore), native=False) == reneged
    assert _tie_outcomes(lambda env: simpy.Resource(env, 1), native=True) == reneged
    assert (
        _tie_outcomes(lambda env: simpy.PriorityResource(env, 1), native=True)
        == reneged
    )
