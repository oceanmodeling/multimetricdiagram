"""patternonly=True on the multimetric diagram (issue #26)."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import multimetricdiagram as mmd
from multimetricdiagram.alt import taylor

OBS = np.array([1.0, 2.5, 3.0, 4.5, 6.0, 5.5, 7.0, 8.5])
MOD = np.array([1.5, 2.0, 3.8, 4.0, 6.5, 6.2, 6.9, 9.4])  # MB > 0
OBS_V = np.column_stack([OBS, 0.4 * OBS[::-1]])
MOD_V = np.column_stack([MOD, 0.5 * MOD[::-1]])
OBS_P = np.array([350.0, 10.0, 20.0, 5.0, 340.0, 15.0, 30.0, 355.0])  # degrees
MOD_P = np.array([5.0, 20.0, 25.0, 18.0, 352.0, 30.0, 41.0, 8.0])
CASES = {
    "scalar": (MOD, OBS, None),
    "vector": (MOD_V, OBS_V, None),
    "period": (MOD_P, OBS_P, 360),
}
UNCHANGED = (
    "URMSD",
    "URMSDonSDQ",
    "CC",
    "VS",
    "VD",
    "MSD",
    "OSD",
    "MSDonOSD",
    "SDQ",
    "DIAS",
    "n",
    "ddof",
    "period",
)


def _pair(case, ddof=0):
    model, observation, period = CASES[case]
    m = mmd.calculate_metrics(model, observation, ddof=ddof, period=period)
    p = mmd.calculate_metrics(model, observation, ddof=ddof, period=period, patternonly=True)
    return m, p


# calculate_metrics()


@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("case", list(CASES))
def test_metrics_zero_bias(case, ddof):
    m, p = _pair(case, ddof)
    assert m["MB"] != 0
    assert set(p) == set(m)
    assert p["MB"] == p["MBonSDQ"] == 0
    scale = np.sqrt((m["n"] - ddof) / m["n"])
    assert p["RMSD"] == pytest.approx(m["URMSD"] * scale)
    assert p["RMSDonSDQ"] == pytest.approx(m["URMSDonSDQ"] * scale)
    if ddof == 0:
        assert p["RMSD"] == pytest.approx(p["URMSD"])
    for key in UNCHANGED:
        assert p[key] == m[key]


def test_dias_still_includes_bias():
    m, p = _pair("scalar")
    assert p["DIAS"] == m["DIAS"]
    assert p["DIAS"] == pytest.approx(m["VS"] * m["CC"] - m["MBonSDQ"] ** 2)
    assert p["DIAS"] < p["VS"] * p["CC"]  # not VS*CC - (MBonSDQ = 0)**2


@pytest.mark.parametrize("ddof", [0, 1])
def test_metrics_zero_bias_matches_taylor(ddof):
    p = mmd.calculate_metrics(MOD, OBS, ddof=ddof, patternonly=True)
    t = taylor.calculate_metrics(MOD, OBS, ddof=ddof, patternonly=True)
    for key in ("MB", "RMSD", "URMSD"):
        assert p[key] == t[key]


@pytest.mark.parametrize("bad", [1, 0, "yes", None])
def test_metrics_non_bool_raises(bad):
    with pytest.raises(TypeError, match="patternonly must be a bool"):
        mmd.calculate_metrics(MOD, OBS, patternonly=bad)


def test_metrics_numpy_bool_accepted():
    p = mmd.calculate_metrics(MOD, OBS, patternonly=np.bool_(True))
    assert p["MB"] == 0


# make_fig_axes()


def _radial_label(artists):
    (label,) = [t for t in artists["sector_text"] if "URMSD/SDQ" in t.get_text()]
    return label


@pytest.mark.parametrize("outer_ring", [False, True])
def test_axes_no_keys_and_label_in_same_place(outer_ring):
    m, p = _pair("scalar")
    fig_d, _, _, art_d = mmd.make_fig_axes([m], outer_ring=outer_ring, return_artists=True)
    fig_p, ax_p, _, art_p = mmd.make_fig_axes(
        [p], outer_ring=outer_ring, patternonly=True, return_artists=True
    )
    assert len(art_d["markerstick_keys"]) > 0
    assert art_p["markerstick_keys"] == []
    label_d, label_p = _radial_label(art_d), _radial_label(art_p)
    assert label_d.get_text() == "RMSD/SDQ,\nURMSD/SDQ"
    assert label_p.get_text() == "\nURMSD/SDQ"
    assert not [t for t in art_p["sector_text"] if "RMSD/SDQ," in t.get_text()]
    fig_d.canvas.draw()
    fig_p.canvas.draw()
    ext_d = label_d.get_window_extent(fig_d.canvas.get_renderer())
    ext_p = label_p.get_window_extent(fig_p.canvas.get_renderer())
    np.testing.assert_allclose(ext_p.bounds, ext_d.bounds)
    # the URMSD/SDQ line: same text, size and offset within the label
    line_d = label_d._get_layout(fig_d.canvas.get_renderer())[1][1]
    line_p = label_p._get_layout(fig_p.canvas.get_renderer())[1][1]
    assert line_p == line_d
    assert ax_p._mmd_patternonly is True
    assert len(art_p["sector_text"]) == len(art_d["sector_text"])


def test_axes_default_unchanged_and_attribute_stored():
    m, _ = _pair("scalar")
    _, ax, _, art = mmd.make_fig_axes([m], return_artists=True)
    assert ax._mmd_patternonly is False
    assert len(art["markerstick_keys"]) == 20


def test_axes_biased_metrics_raise():
    m, p = _pair("scalar")
    with pytest.raises(ValueError, match=r"metrics\[1\] has MB != 0"):
        mmd.make_fig_axes([p, m], patternonly=True)
    mmd.make_fig_axes([], patternonly=True)  # blank diagram allowed


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_axes_non_bool_raises(bad):
    with pytest.raises(TypeError, match="patternonly must be a bool"):
        mmd.make_fig_axes([], patternonly=bad)


# add_markerstick(), add_markersticks()


def test_marker_position_unchanged_and_zero_length_stick():
    m, p = _pair("scalar")
    _, ax_d, _ = mmd.make_fig_axes([m])
    _, ax_p, _ = mmd.make_fig_axes([p], patternonly=True)
    ms_d = mmd.add_markerstick(ax_d, m)
    ms_p = mmd.add_markerstick(ax_p, p)
    np.testing.assert_allclose(ms_p.marker.get_offsets(), ms_d.marker.get_offsets())
    xs, ys = ms_p.stick.get_data()
    np.testing.assert_allclose([xs[0], ys[0]], [xs[1], ys[1]])  # zero length
    assert ms_d.stick.get_xydata()[0].tolist() != ms_d.stick.get_xydata()[1].tolist()


@pytest.mark.parametrize("case", list(CASES))
def test_marker_position_unchanged_all_cases(case):
    m, p = _pair(case)
    _, ax_d, _ = mmd.make_fig_axes([m], outer_ring=True)
    _, ax_p, _ = mmd.make_fig_axes([p], outer_ring=True, patternonly=True)
    np.testing.assert_allclose(
        mmd.add_markerstick(ax_p, p).marker.get_offsets(),
        mmd.add_markerstick(ax_d, m).marker.get_offsets(),
    )


def test_markerstick_biased_on_patternonly_diagram_raises_before_drawing():
    m, _ = _pair("scalar")
    _, ax, _ = mmd.make_fig_axes([], patternonly=True)
    n_before = len(ax.get_children())
    with pytest.raises(ValueError, match=r"pattern-only \(make_fig_axes\(patternonly=True\)\)"):
        mmd.add_markerstick(ax, m)
    assert len(ax.get_children()) == n_before


def test_markersticks_biased_on_patternonly_diagram_raises_before_drawing():
    m, p = _pair("scalar")
    _, ax, _ = mmd.make_fig_axes([], patternonly=True)
    n_before = len(ax.get_children())
    with pytest.raises(ValueError, match=r"MB != 0"):
        mmd.add_markersticks(ax, [p, m])  # the first is valid: still nothing drawn
    assert len(ax.get_children()) == n_before


def test_markerstick_zero_bias_on_default_diagram_warns():
    _, p = _pair("scalar")
    _, ax, _ = mmd.make_fig_axes([p])
    with pytest.warns(UserWarning, match=r"MB = 0.*make_fig_axes\(patternonly=True\)") as rec:
        mmd.add_markerstick(ax, p)
    assert rec[0].filename == __file__


def test_markersticks_zero_bias_on_default_diagram_warns():
    _, p = _pair("scalar")
    _, ax, _ = mmd.make_fig_axes([p, p])
    with pytest.warns(UserWarning, match=r"MB = 0") as rec:
        mmd.add_markersticks(ax, [p, p])
    assert len([w for w in rec if "MB = 0" in str(w.message)]) == 2


def test_same_message_as_taylor():
    _, p = _pair("scalar")
    _, ax, _ = mmd.make_fig_axes([p])
    t = taylor.calculate_metrics(MOD, OBS, patternonly=True)
    _, ax_t, _ = taylor.make_fig_axes([t])
    messages = []
    for add, axes, metrics in ((mmd.add_markerstick, ax, p), (taylor.add_markerstick, ax_t, t)):
        with pytest.warns(UserWarning, match=r"MB = 0") as rec:
            add(axes, metrics)
        messages.append(str(rec[0].message))
    assert messages[0] == messages[1]
    m, _ = _pair("scalar")
    _, ax_p, _ = mmd.make_fig_axes([], patternonly=True)
    _, ax_tp, _ = taylor.make_fig_axes([], left_quadrant=False, patternonly=True)
    errors = []
    for add, axes, metrics in (
        (mmd.add_markerstick, ax_p, m),
        (taylor.add_markerstick, ax_tp, taylor.calculate_metrics(MOD, OBS)),
    ):
        with pytest.raises(ValueError) as err:
            add(axes, metrics)
        errors.append(str(err.value))
    assert errors[0] == errors[1]


def test_no_warning_without_make_fig_axes():
    _, p = _pair("scalar")
    fig = plt.figure()
    ax = fig.add_subplot(projection="polar")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ms = mmd.add_markerstick(ax, p)
    xs, ys = ms.stick.get_data()
    np.testing.assert_allclose([xs[0], ys[0]], [xs[1], ys[1]])  # zero length


def test_no_warning_on_patternonly_diagram_or_for_biased_default():
    m, p = _pair("scalar")
    _, ax_p, _ = mmd.make_fig_axes([p], patternonly=True)
    _, ax_d, _ = mmd.make_fig_axes([m])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mmd.add_markerstick(ax_p, p)
        mmd.add_markerstick(ax_d, m)


def test_color_by_dias():
    observation = np.linspace(0.0, 10.0, 40)
    rng = np.random.default_rng(0)
    models = [
        observation * gain + bias + rng.normal(0, 0.8, observation.size)
        for gain, bias in [(0.9, 0.5), (1.1, -1.0), (0.8, 2.0)]
    ]
    biased = [mmd.calculate_metrics(mod, observation) for mod in models]
    metrics = [mmd.calculate_metrics(mod, observation, patternonly=True) for mod in models]
    _, ax, _ = mmd.make_fig_axes(metrics, patternonly=True)
    result = mmd.add_markersticks(ax, metrics, color_by="DIAS")
    dias = [m["DIAS"] for m in biased]
    np.testing.assert_allclose(result.mappable.get_array(), dias)
    assert result.colorbar is not None
    assert result.mappable.norm.vmin == min(dias) and result.mappable.norm.vmax == max(dias)
    for ms in result.markersticks:
        xs, ys = ms.stick.get_data()
        np.testing.assert_allclose([xs[0], ys[0]], [xs[1], ys[1]])  # zero length
