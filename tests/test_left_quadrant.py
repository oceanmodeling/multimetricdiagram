"""taylor.make_fig_axes(metrics, left_quadrant=...): the diagram with or without its left quadrant
(CC < 0)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from multimetricdiagram.alt import taylor
from multimetricdiagram.alt.taylor.axes import _OPTIONS_ATTR

T = 2 * np.pi * np.arange(40) / 40
OBS = np.sin(T)
POS = taylor.calculate_metrics(1.3 * np.sin(T - 0.4) + 0.1, OBS)  # CC = 0.92
NEG = taylor.calculate_metrics(0.8 * np.sin(T - 2.5) + 0.1, OBS)  # CC = -0.80
# orthogonal anomalies: CC == 0 exactly
ZERO = taylor.calculate_metrics(
    np.array([2.0, 2.0, -2.0, -2.0]) + 0.1, np.array([1.0, -1.0, 1.0, -1.0])
)
# constant vector model: CC = 0 but for rounding (about -1.6e-17)
ROUNDING = taylor.calculate_metrics(
    np.tile([0.3, -0.2], (10, 1)), np.random.default_rng(0).normal(0.0, 0.1, (10, 2))
)


def _has_left_quadrant(ax):
    """Whether the axes span CC 0 to -1 too; checked against the stored option."""
    theta_max = np.rad2deg(ax.get_xlim()[1])
    assert theta_max == pytest.approx(90) or theta_max == pytest.approx(180)
    assert getattr(ax, _OPTIONS_ATTR)["left_quadrant"] is bool(theta_max > 135)
    return bool(theta_max > 135)


# --- the metrics and left_quadrant arguments -----------------------------------------------


def test_test_metrics_are_as_described():
    assert POS["CC"] > 0 and NEG["CC"] < 0 and ZERO["CC"] == 0
    assert -1e-15 < ROUNDING["CC"] < 0


def test_metrics_is_required():
    with pytest.raises(TypeError, match="metrics"):
        taylor.make_fig_axes()


@pytest.mark.parametrize(
    "metrics",
    [None, POS, "CC", 1, {}, [POS, None], [{"MSD": 1.0}], [[POS]], iter([POS])],
    ids=["None", "dict", "str", "int", "empty-dict", "None-item", "no-CC", "nested", "iterator"],
)
def test_invalid_metrics_raise_value_error(metrics):
    n_figs = len(plt.get_fignums())
    with pytest.raises(ValueError, match="metrics must be a list or tuple"):
        taylor.make_fig_axes(metrics)
    assert len(plt.get_fignums()) == n_figs  # raised before creating a figure


@pytest.mark.parametrize(
    "metrics, left_quadrant, drawn",
    [
        ([], None, True),
        ((), None, True),
        ([POS], None, False),
        ((POS, POS), None, False),
        ((POS, NEG), None, True),
        ([ZERO], None, False),
        ([ROUNDING], None, False),
        ([{**ZERO, "CC": -1e-13}], None, False),
        ([POS, {**ZERO, "CC": -1e-9}], None, True),
        ([POS, NEG], None, True),
        ([], False, False),
        ([POS], True, True),
        ([POS], np.True_, True),
        ([], np.False_, False),
        ([POS, NEG], False, False),  # does not raise here: add_markerstick() does
        ([POS, NEG], True, True),
    ],
)
def test_left_quadrant_choice(metrics, left_quadrant, drawn):
    ax = taylor.make_fig_axes(metrics, left_quadrant=left_quadrant)[1]
    assert _has_left_quadrant(ax) is drawn
    ax = taylor.make_fig_axes(metrics=metrics, left_quadrant=left_quadrant)[1]
    assert _has_left_quadrant(ax) is drawn


@pytest.mark.parametrize(
    "options", [{}, {"normalized": False, "units": "m", "osd": 2, "r_max": 4}]
)
def test_blank_diagram_has_both_quadrants(options):
    ax = taylor.make_fig_axes([], **options)[1]
    assert _has_left_quadrant(ax)
    assert ax.get_ylim()[1] == options.get("r_max", 1.5)


@pytest.mark.parametrize(
    "left_quadrant", [0, 1, 2, 3, -1, np.int64(1), 1.0, 1.5, "True", "1", [1], [True]], ids=repr
)
def test_invalid_left_quadrant_raises_value_error(left_quadrant):
    n_figs = len(plt.get_fignums())
    with pytest.raises(ValueError, match="left_quadrant must be None") as excinfo:
        taylor.make_fig_axes([POS], left_quadrant=left_quadrant)
    assert str(excinfo.value) == (
        f"left_quadrant must be None (automatic), True or False, got {left_quadrant!r}"
    )
    assert len(plt.get_fignums()) == n_figs


@pytest.mark.parametrize("quadrants", [None, 1, 2])
def test_quadrants_raises_type_error_naming_left_quadrant(quadrants):
    with pytest.raises(
        TypeError, match=r"unexpected keyword argument.*'quadrants'; valid names: .*left_quadrant"
    ):
        taylor.make_fig_axes([POS], quadrants=quadrants)


# --- add_markerstick() ---------------------------------------------------------------------


def _n_artists(ax):
    return len(ax.get_children())


@pytest.mark.parametrize("metrics, left_quadrant", [([POS], None), ([POS, NEG], False)])
def test_negative_cc_without_left_quadrant_raises_and_draws_nothing(metrics, left_quadrant):
    ax = taylor.make_fig_axes(metrics, left_quadrant=left_quadrant)[1]
    before = _n_artists(ax)
    with pytest.raises(ValueError, match="outside a diagram without the left quadrant") as excinfo:
        taylor.add_markerstick(ax, NEG, label_info={"text": "A"})
    message = str(excinfo.value)
    assert repr(NEG["CC"]) in message  # the value and both fixes
    assert "metrics for all markersticks to make_fig_axes()" in message
    assert "make_fig_axes(..., left_quadrant=True)" in message
    assert _n_artists(ax) == before


def test_negative_cc_is_drawn_with_left_quadrant():
    ax = taylor.make_fig_axes([POS], left_quadrant=True)[1]
    theta, _r = taylor.add_markerstick(ax, NEG).marker.get_offsets()[0]
    assert theta == pytest.approx(np.arccos(NEG["CC"])) and theta > np.pi / 2


@pytest.mark.parametrize(
    "metrics",
    [ZERO, {**ZERO, "CC": -1.6e-17}, {**ZERO, "CC": -1e-13}, ROUNDING],
    ids=["zero", "set", "set-1e-13", "computed"],
)
def test_zero_and_rounding_level_negative_cc_are_drawn_without_left_quadrant(metrics):
    ax = taylor.make_fig_axes([metrics])[1]
    assert not _has_left_quadrant(ax)
    theta, r = taylor.add_markerstick(ax, metrics).marker.get_offsets()[0]
    assert theta == pytest.approx(np.pi / 2) and r == pytest.approx(metrics["MSDonOSD"])


# --- the drawing ---------------------------------------------------------------------------


@pytest.mark.parametrize("left_quadrant", [False, True])
def test_negative_cc_radials_and_labels_only_with_left_quadrant(left_quadrant):
    artists = taylor.make_fig_axes([POS], left_quadrant=left_quadrant, return_artists=True)[3]
    ccs = [np.cos(line.get_xdata()[0]) for line in artists["cc_radials"]]
    assert any(cc < -0.01 for cc in ccs) is left_quadrant
    assert len(artists["cc_tick_labels"]) == (24 if left_quadrant else 12)


def test_adjust_markerstick_labels_without_left_quadrant():
    # on the MSD/OSD axis (CC = 0) the label would reach past the sector, so it must move
    ax = taylor.make_fig_axes([ZERO], r_max=3)[1]
    assert not _has_left_quadrant(ax)
    result = taylor.add_markerstick(ax, ZERO, label_info={"text": "A long label"})
    moved = taylor.adjust_markerstick_labels(ax, [result])
    assert [label for label, _line in moved] == result.labels
    x0 = result.labels[0].get_window_extent().x0
    assert x0 >= ax.transData.transform((np.pi / 2, 1.0))[0]
