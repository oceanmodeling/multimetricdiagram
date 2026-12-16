"""make_fig_axes(metrics, outer_ring=...): the diagram with or without its outer ring (CC < 0)."""

import io

import matplotlib.pyplot as plt
import numpy as np
import pytest

import multimetricdiagram as mmd

T = 2 * np.pi * np.arange(40) / 40
OBS = np.sin(T)
POS = mmd.calculate_metrics(1.3 * np.sin(T - 0.4) + 0.1, OBS)  # CC = 0.92
NEG = mmd.calculate_metrics(0.8 * np.sin(T - 2.5), OBS)  # CC = -0.80
# orthogonal anomalies: CC == 0 and URMSD/SDQ == 1 exactly
ZERO = mmd.calculate_metrics(np.array([2.0, 2.0, -2.0, -2.0]), np.array([1.0, -1.0, 1.0, -1.0]))
# constant vector model: CC = 0 but for rounding (about -1.6e-17)
ROUNDING = mmd.calculate_metrics(
    np.tile([0.3, -0.2], (10, 1)), np.random.default_rng(0).normal(0.0, 0.1, (10, 2))
)
# marker inside r = 1, stick end outside it
LONG_STICK = mmd.calculate_metrics(1.1 * np.sin(T - 1.2) + 1.2, OBS)

# name -> metrics and outer_ring argument, giving a diagram without or with the outer ring
SETTINGS = {
    "auto-without": ([POS], None),
    "auto-with": ([POS, NEG], None),
    "outer_ring=False": ([POS], False),
    "outer_ring=True": ([POS], True),
}


def _r_max(ax):
    return ax.get_ylim()[1]


def _drawn_figure(setting, **kwargs):
    metrics, outer_ring = SETTINGS[setting]
    fig, ax, _l, artists = mmd.make_fig_axes(
        metrics, outer_ring=outer_ring, return_artists=True, **kwargs
    )
    fig.canvas.draw()
    return fig, ax, artists


def _box_in(fig, artist):
    """An artist's bounding box (x0, y0, x1, y1) on the page, in inches."""
    return artist.get_window_extent().extents / fig.dpi


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _tick_labels(ax):
    return [t for t in ax.yaxis.get_ticklabels() if t.get_text()]


# --- the metrics and outer_ring arguments --------------------------------------------------


def test_test_metrics_are_as_described():
    assert POS["CC"] > 0 and NEG["CC"] < 0
    assert ZERO["CC"] == 0 and ZERO["URMSDonSDQ"] == 1
    assert -1e-15 < ROUNDING["CC"] < 0
    assert LONG_STICK["CC"] > 0 and LONG_STICK["URMSDonSDQ"] < 1 < LONG_STICK["RMSDonSDQ"]


def test_metrics_is_required():
    with pytest.raises(TypeError, match="metrics"):
        mmd.make_fig_axes()


@pytest.mark.parametrize(
    "metrics",
    [None, POS, "CC", 1, {}, [POS, None], [{"VS": 1.0}], [[POS]], iter([POS])],
    ids=["None", "dict", "str", "int", "empty-dict", "None-item", "no-CC", "nested", "iterator"],
)
def test_invalid_metrics_raise_value_error(metrics):
    n_figs = len(plt.get_fignums())
    with pytest.raises(ValueError, match="metrics must be a list or tuple"):
        mmd.make_fig_axes(metrics)
    assert len(plt.get_fignums()) == n_figs  # raised before creating a figure


@pytest.mark.parametrize(
    "metrics, outer_ring, r_max",
    [
        ([], None, np.sqrt(2)),
        ((), None, np.sqrt(2)),
        ([POS], None, 1),
        ((POS, POS), None, 1),
        ([ZERO], None, 1),
        ([{**ZERO, "CC": -1.6e-17}], None, 1),
        ([POS, {**ZERO, "CC": -1e-9}], None, np.sqrt(2)),
        ([POS, NEG], None, np.sqrt(2)),
        ([], False, 1),
        ([POS], True, np.sqrt(2)),
        ([POS], np.True_, np.sqrt(2)),
        ([], np.False_, 1),
        ([POS, NEG], False, 1),  # does not raise here: add_markerstick() does
        ([POS, NEG], True, np.sqrt(2)),
    ],
)
def test_outer_ring_choice(metrics, outer_ring, r_max):
    assert _r_max(mmd.make_fig_axes(metrics, outer_ring=outer_ring)[1]) == pytest.approx(r_max)
    ax = mmd.make_fig_axes(metrics=metrics, outer_ring=outer_ring)[1]
    assert _r_max(ax) == pytest.approx(r_max)


@pytest.mark.parametrize(
    "outer_ring", [0, 1, 2, 3, -1, np.int64(1), 1.0, 1.5, "True", "1", [1], [True]], ids=repr
)
def test_invalid_outer_ring_raises_value_error(outer_ring):
    n_figs = len(plt.get_fignums())
    with pytest.raises(ValueError, match="outer_ring must be None") as excinfo:
        mmd.make_fig_axes([POS], outer_ring=outer_ring)
    assert str(excinfo.value) == (
        f"outer_ring must be None (automatic), True or False, got {outer_ring!r}"
    )
    assert len(plt.get_fignums()) == n_figs


# --- add_markerstick() ---------------------------------------------------------------------


def _n_artists(ax):
    return len(ax.get_children())


@pytest.mark.parametrize("metrics, outer_ring", [([POS], None), ([POS, NEG], False)])
def test_negative_cc_without_outer_ring_raises_and_draws_nothing(metrics, outer_ring):
    ax = mmd.make_fig_axes(metrics, outer_ring=outer_ring)[1]
    before = _n_artists(ax)
    with pytest.raises(ValueError, match="outside a diagram without the outer ring") as excinfo:
        mmd.add_markerstick(ax, NEG, label_info={"text": "A"})
    message = str(excinfo.value)
    assert repr(NEG["CC"]) in message  # the value and both fixes
    assert "make_fig_axes()" in message and "outer_ring=True" in message
    assert _n_artists(ax) == before


def test_negative_cc_is_drawn_with_outer_ring_and_on_plain_polar_axes():
    plain = plt.figure().add_subplot(projection="polar")
    for ax in (mmd.make_fig_axes([POS], outer_ring=True)[1], plain):
        assert mmd.add_markerstick(ax, NEG).marker.get_offsets()[0][1] > 1


def test_zero_cc_is_allowed_without_outer_ring():
    marker = mmd.add_markerstick(mmd.make_fig_axes([ZERO])[1], ZERO).marker
    assert marker.get_offsets()[0][1] == pytest.approx(1)


@pytest.mark.parametrize("metrics", [{**ZERO, "CC": -1.6e-17}, ROUNDING], ids=["set", "computed"])
def test_rounding_level_negative_cc_is_drawn_without_outer_ring(metrics):
    ax = mmd.make_fig_axes([metrics])[1]
    assert _r_max(ax) == 1
    theta, r = mmd.add_markerstick(ax, metrics).marker.get_offsets()[0]
    assert np.isfinite(theta) and r == pytest.approx(1)


def test_stick_past_the_outer_boundary_is_drawn_unclipped():
    fig, ax, _l = mmd.make_fig_axes([LONG_STICK])
    assert _r_max(ax) == 1

    def render():
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        buf.seek(0)
        return plt.imread(buf)

    blank = render()
    stick = mmd.add_markerstick(ax, LONG_STICK).stick
    assert not stick.get_clip_on()
    r = float(stick.get_ydata()[1])
    assert r == pytest.approx(LONG_STICK["RMSDonSDQ"]) and r > 1
    # ink just inside the stick's end, which is beyond the boundary but on the page
    (x0, y0), (x1, y1) = ax.transData.transform(np.column_stack(stick.get_data()))
    x, y = np.array([x1, y1]) + 0.03 * np.array([x0 - x1, y0 - y1])
    assert ax.transData.inverted().transform((x, y))[1] > 1
    changed = np.any(render() != blank, axis=2)
    scale = 100 / fig.dpi
    row, col = int(changed.shape[0] - y * scale), int(x * scale)
    assert changed[row - 2 : row + 3, col - 2 : col + 3].any()


# --- the drawing ---------------------------------------------------------------------------


@pytest.mark.parametrize("setting, n_sets", [("outer_ring=False", 2), ("outer_ring=True", 3)])
def test_negative_contours_only_with_outer_ring(setting, n_sets):
    _fig, _ax, artists = _drawn_figure(setting)
    levels = [level for cs in artists["cc_contours"] for level in cs.levels]
    assert len(artists["cc_contours"]) == n_sets
    assert any(level < 0 for level in levels) is (n_sets == 3)


def test_boundary_without_outer_ring_is_the_black_spine_below_the_markersticks():
    _fig, ax, artists = _drawn_figure("outer_ring=False")
    assert artists["unit_circle"] == []
    spine = ax.spines["polar"]
    assert spine.get_visible() and spine.get_edgecolor()[:3] == (0, 0, 0)
    assert spine.get_zorder() < 2
    radii = [line.get_ydata()[0] for line in artists["circular_gridlines"]]
    assert radii == pytest.approx([0.2, 0.4, 0.6, 0.8])


CAPTION_START = [
    "CC: white contours",
    "Inner to outer:",
    "dotted +0.98",
    "solid +0.9 to +0.1 by -0.1",
]


@pytest.mark.parametrize(
    "setting, end",
    [
        ("outer_ring=False", ["outer boundary 0.0"]),
        ("outer_ring=True", ["solid thick 0.0", "dashed -0.1 to -0.9 by -0.1"]),
    ],
)
def test_cc_caption_lines(setting, end):
    _fig, _ax, artists = _drawn_figure(setting)
    assert [patch._text for patch in artists["cc_caption"]] == CAPTION_START + end


@pytest.mark.parametrize(
    "setting, labels",
    [
        ("outer_ring=False", ["0.2", "0.4", "0.6", "0.8"]),
        ("outer_ring=True", ["0.2", "0.4", "0.6", "0.8", "1.0", "1.2"]),
    ],
)
def test_r_tick_labels(setting, labels):
    _fig, ax, _artists = _drawn_figure(setting)
    assert [t.get_text() for t in _tick_labels(ax)] == labels


def test_page_layout_does_not_depend_on_outer_ring():
    fig1, _ax1, art1 = _drawn_figure("outer_ring=False")
    fig2, _ax2, art2 = _drawn_figure("outer_ring=True")
    for ax1, ax2 in zip(fig1.axes, fig2.axes, strict=True):
        np.testing.assert_allclose(ax1.get_position().extents, ax2.get_position().extents)
    for key in ("sector_text", "markerstick_keys"):
        for a, b in zip(art1[key], art2[key], strict=True):
            np.testing.assert_allclose(_box_in(fig1, a), _box_in(fig2, b), atol=1e-6)
    for a, b in zip(art1["cc_caption"][:4], art2["cc_caption"][:4], strict=True):
        np.testing.assert_allclose(_box_in(fig1, a), _box_in(fig2, b), atol=1e-6)


@pytest.mark.parametrize("setting", list(SETTINGS))
def test_rmsd_label_position_and_clearance(setting):
    fig, ax, artists = _drawn_figure(setting)
    label = artists["sector_text"][2]
    assert label.get_text() == "RMSD/SDQ,\nURMSD/SDQ"
    box = _box_in(fig, label)
    fig2, _ax2, artists2 = _drawn_figure("outer_ring=True")
    np.testing.assert_allclose(box, _box_in(fig2, artists2["sector_text"][2]), atol=1e-6)
    others = _tick_labels(ax) + artists["cc_caption"]
    assert not [o for o in others if _overlap(box, _box_in(fig, o))]


def _ink_gaps_in(outer_ring, dpi=200):
    """Gaps (inches) between the drawn ink of the RMSD/SDQ label and of its neighbors."""
    fig, ax, _l, artists = mmd.make_fig_axes([], outer_ring=outer_ring, return_artists=True)
    fig.set_dpi(dpi)

    def render():
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba()).astype(int)

    full = render()

    def ink(hide, show):
        """Pixel positions (n, 2) that change when something is hidden."""
        hide()
        changed = np.any(render() != full, axis=2)
        show()
        return np.argwhere(changed)

    def ink_of(shown):
        return ink(
            lambda: [a.set_visible(False) for a in shown],
            lambda: [a.set_visible(True) for a in shown],
        )

    label = ink_of([artists["sector_text"][2]])
    others = {
        "r tick labels": ink(
            lambda: ax.tick_params(axis="y", labelcolor="none"),
            lambda: ax.tick_params(axis="y", labelcolor="k"),
        ),
        "CC caption": ink_of(artists["cc_caption"]),
        "grayscale bar and title": ink_of([artists["grayscale_bar_ax"]]),
    }
    gaps = {}
    for name, pixels in others.items():
        assert len(pixels)
        near = np.all(
            (pixels > label.min(axis=0) - dpi) & (pixels < label.max(axis=0) + dpi), axis=1
        )  # within an inch
        # pixel centers are one pixel farther apart than the ink between them
        nearest = [np.hypot(*(pixels[near] - p).T).min() for p in label]
        gaps[name] = (min(nearest) - 1) / dpi
    return gaps


@pytest.mark.parametrize("outer_ring", [False, True])
def test_rmsd_label_ink_gap_is_at_least_a_tenth_of_an_inch(outer_ring):
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        gaps = _ink_gaps_in(outer_ring)
    assert len(gaps) == 3 and min(gaps.values()) >= 0.10, gaps


@pytest.mark.parametrize("setting", list(SETTINGS))
def test_r_tick_labels_clear_the_grayscale_bar(setting):
    fig, ax, artists = _drawn_figure(setting)
    bar = artists["grayscale_bar_ax"]
    fixed = [_box_in(fig, bar), _box_in(fig, bar.title)]
    ticks = [_box_in(fig, t) for t in _tick_labels(ax)]
    assert ticks and not any(_overlap(t, f) for t in ticks for f in fixed)


def test_adjust_markerstick_labels_without_outer_ring():
    # one label on its own marker, and one reaching past the boundary at r = 1: both must move
    metrics = [POS, ZERO]
    fig, ax, _l = mmd.make_fig_axes(metrics)
    assert _r_max(ax) == 1
    results = [
        mmd.add_markerstick(ax, m, label_info={"text": "Label", "position": position})
        for m, position in zip(metrics, (None, "outside"), strict=True)
    ]
    moved = mmd.adjust_markerstick_labels(ax, results)
    fig.canvas.draw()
    labels = [result.labels[0] for result in results]
    assert [label for label, _line in moved] == labels
    for label in labels:
        x0, y0, x1, y1 = label.get_path().get_extents().extents
        corners = label.get_transform().transform([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        theta, r = ax.transData.inverted().transform(corners).T
        assert np.all(r <= 1)
        assert np.all(np.mod(theta + np.pi / 4, 2 * np.pi) <= 1.5 * np.pi)
