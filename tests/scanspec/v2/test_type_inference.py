"""Type-inference verification for the scanspec.v2 Sync/Monitors API.

Demonstrates that pyright infers ``DetectorT`` for ``Sync[AxisT, DetectorT,
MonitorT]`` from the ``trigger_group`` argument, and ``MonitorT`` for
``Monitors[AxisT, DetectorT, MonitorT]`` from the ``monitors`` argument,
without any annotation. Both default to ``Never``, so a motion-only spec
needs no annotation either.

These tests are checked statically by pyright (``tox -e type-checking``) and
executed by pytest (``assert_type`` is a no-op at runtime in Python ≥ 3.11).
"""

from __future__ import annotations

import warnings
from typing import Never, assert_type

import pytest
from pydantic import BaseModel, ValidationError

from scanspec.v2.core import (
    ContinuousStream,
    DetectorGroup,
    MonitorStream,
    Scan,
    TriggerFollower,
    TriggerGroup,
)
from scanspec.v2.specs import (
    Concat,
    ContinuousStreams,
    Linspace,
    Monitors,
    Sync,
)

# ---------------------------------------------------------------------------
# Inference assertions
# ---------------------------------------------------------------------------

motion = Linspace("x", 0.0, 1.0, 100)


def test_detector_t_inferred_monitor_t_defaults_to_never() -> None:
    """Pyright infers DetectorT=str from trigger_group; MonitorT=Never always.

    MonitorT is a PEP 696 TypeVar with ``default=Never``, and no ``Sync``
    field mentions it (monitors live on the ``Monitors`` wrapper), so a
    standalone ``Sync(...)`` always infers MonitorT=Never.
    """
    spec = Sync(
        motion,
        trigger_group=TriggerGroup(
            detectors=frozenset({"saxs", "waxs"}),
            exposures_per_collection=1,
            collections_per_event=1,
            livetime=0.003,
            deadtime=0.001,
        ),
    )
    assert_type(spec, Sync[str, str, Never])


def test_monitor_t_inferred_from_monitors() -> None:
    """Pyright infers MonitorT=str from ``monitors``, with no annotation.

    The inner spec's own MonitorT (Never for a bare ``Sync``) doesn't
    constrain the wrapper's: ``Monitors.spec`` accepts an inner spec of any
    MonitorT, since an inner spec can never carry monitors itself.
    """
    spec = Monitors(
        Sync(
            motion,
            trigger_group=TriggerGroup(
                detectors=frozenset({"saxs", "waxs"}),
                exposures_per_collection=1,
                collections_per_event=1,
                livetime=0.003,
                deadtime=0.001,
            ),
        ),
        monitors=[MonitorStream("dcm_temp", "dcm_temperature")],
    )
    assert_type(spec, Monitors[str, str, str])


def test_monitor_and_detector_t_inferred_through_continuous_streams() -> None:
    """Pyright infers all three type arguments through ``ContinuousStreams``.

    DetectorT comes from the ``ContinuousStream`` detector groups and MonitorT
    from the inner ``Monitors`` wrapper; no annotation is needed.
    """
    spec = ContinuousStreams(
        Monitors(
            Sync(
                motion,
                trigger_group=TriggerGroup(
                    detectors=frozenset({"saxs", "waxs"}),
                    exposures_per_collection=1,
                    collections_per_event=1,
                    livetime=0.003,
                    deadtime=0.001,
                ),
            ),
            monitors=[MonitorStream("dcm_temp", "dcm_temperature")],
        ),
        continuous_streams=[
            ContinuousStream(
                "cameras",
                [
                    DetectorGroup(
                        exposures_per_collection=1,
                        collections_per_event=1,
                        livetime=0.048,
                        deadtime=0.001,
                        detectors=["front_cam", "side_cam"],
                    )
                ],
            )
        ],
    )
    assert_type(spec, ContinuousStreams[str, str, str])


def _det_sync(start: float) -> Sync[str, str, Never]:
    return Sync(
        Linspace("x", start, start + 1.0, 3),
        trigger_group=TriggerGroup(
            detectors=frozenset({"det"}),
            exposures_per_collection=1,
            collections_per_event=1,
            livetime=0.1,
            deadtime=0.01,
        ),
    )


def test_detector_t_defaults_to_never_for_motion_only_sync() -> None:
    """A Sync without a trigger_group infers DetectorT=Never, unannotated."""
    spec = Sync(motion, fly=True, duration=0.1)
    assert_type(spec, Sync[str, Never, Never])
    assert_type(spec.compile(), Scan[str, Never, Never])


def test_concat_unions_detector_types() -> None:
    """A motion-only Sync concatenates with a detector Sync, either way round.

    The motion-only side's windows have no trigger sequences; the
    detector side's windows carry ``det``, all in one ``primary`` stream.
    """
    move = Sync(Linspace("x", 0.0, 1.0, 3), duration=0.5)
    assert_type(move.concat(_det_sync(1.0)), Concat[str, str, Never])
    assert_type(_det_sync(1.0).concat(move), Concat[str, str, Never])
    assert_type(move.concat(move), Concat[str, Never, Never])

    scan = move.concat(_det_sync(1.0)).compile()
    assert [ws.name for ws in scan.windowed_streams] == ["primary"]
    assert [g.detectors for g in scan.windowed_streams[0].detector_groups] == [["det"]]
    windows = list(scan)
    assert len(windows) == 6
    assert [w.trigger_sequences == [] for w in windows] == [True] * 3 + [False] * 3


@pytest.mark.parametrize(
    "model", [TriggerGroup, TriggerFollower, Sync, Concat, Monitors, ContinuousStreams]
)
def test_never_identifiers_build_without_warnings(model: type[BaseModel]) -> None:
    """Models generic in DetectorT/MonitorT build their schema warning-free.

    Unparametrized, those TypeVars resolve to their ``Never`` default,
    which pydantic has no schema for.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.model_rebuild(force=True)


def test_parametrized_trigger_group_validates_detectors() -> None:
    """The Never default doesn't stop a parametrized model validating."""
    with pytest.raises(ValidationError):
        TriggerGroup[str](
            detectors=frozenset({1}),  # pyright: ignore[reportArgumentType]
            exposures_per_collection=1,
            collections_per_event=1,
            livetime=0.1,
            deadtime=0.01,
        )
