"""Tests for add_markersticks() and colorbar support (multimetric and Taylor diagrams)."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import BoundaryNorm, Normalize, to_rgba

import multimetricdiagram as mmd
from multimetricdiagram.alt import taylor
from multimetricdiagram.markerstick import MarkerStick, MarkerSticks

T = 2 * np.pi * np.arange(60) / 60
OBS = np.sin(T)
MODS = [
    1.1 * np.sin(T - 0.1) + 0.1,
    0.8 * np.sin(T - 0.4) - 0.2,
    1.4 * np.sin(T - 0.8) + 0.3,
]
MOD_NEG = 0.9 * np.sin(T - 2.6) + 0.1
STNS = ['A01', 'B02', 'C03']
DEPTHS = [12.0, 30.0, 52.0]


def _mmd_metrics(include_neg=False):
    mods = [*MODS, MOD_NEG] if include_neg else MODS
    return [mmd.calculate_metrics(mod, OBS) for mod in mods]


def _taylor_metrics(include_neg=False, patternonly=False):
    mods = [*MODS, MOD_NEG] if include_neg else MODS
    return [taylor.calculate_metrics(mod, OBS, patternonly=patternonly) for mod in mods]


# --- multimetric diagram add_markersticks() ------------------------------------------------


def test_add_markersticks_without_color_by_list_and_mapping():
    metrics = _mmd_metrics()
    _fig, ax, _ = mmd.make_fig_axes(metrics)
    res = mmd.add_markersticks(
        ax,
        metrics,
        markerstick_style={'marker': 's', 'color': 'blue'},
        label_info=STNS,
    )
    assert isinstance(res, MarkerSticks)
    assert len(res.markersticks) == 3
    assert all(isinstance(ms, MarkerStick) for ms in res.markersticks)
    assert res.mappable is None and res.colorbar is None
    assert all(len(ms.labels) == 1 for ms in res.markersticks)

    # mapping input {label: metrics_dict}
    _fig2, ax2, _ = mmd.make_fig_axes(metrics)
    res2 = mmd.add_markersticks(ax2, dict(zip(STNS, metrics)))
    assert len(res2.markersticks) == 3
    assert all(len(ms.labels) == 0 for ms in res2.markersticks)


def test_add_markersticks_empty_metrics():
    _fig, ax, _ = mmd.make_fig_axes([])
    res = mmd.add_markersticks(ax, [])
    assert res == MarkerSticks([], None, None)


def test_add_markersticks_color_by_sequence_and_metric_key():
    metrics = _mmd_metrics()
    fig, ax, _ = mmd.make_fig_axes(metrics)
    res = mmd.add_markersticks(
        ax,
        metrics,
        label_info=STNS,
        color_by=DEPTHS,
        color_label='Depth [m]',
        cmap='viridis',
    )
    assert res.mappable is not None
    assert res.colorbar is not None
    assert res.colorbar.ax in fig.axes
    assert res.colorbar.ax.get_xlabel() == 'Depth [m]'
    assert res.mappable.norm.vmin == pytest.approx(12.0)
    assert res.mappable.norm.vmax == pytest.approx(52.0)

    cmap = matplotlib.colormaps['viridis']
    norm = Normalize(vmin=12.0, vmax=52.0)
    for ms, d in zip(res.markersticks, DEPTHS):
        expected_rgb = to_rgba(cmap(norm(d)))[:3]
        assert tuple(to_rgba(ms.stick.get_color())[:3]) == pytest.approx(expected_rgb)

    # color_by metric key infers colorbar label automatically
    _fig2, ax2, _ = mmd.make_fig_axes(metrics)
    res2 = mmd.add_markersticks(ax2, metrics, color_by='DIAS', cmap=matplotlib.colormaps['plasma'])
    assert res2.colorbar is not None
    assert res2.colorbar.ax.get_xlabel() == 'DIAS'


def test_add_markersticks_filled_style_and_no_mutation():
    metrics = _mmd_metrics()
    _fig, ax, _ = mmd.make_fig_axes(metrics)
    style = {'marker': 'o', 'filled': True}
    res = mmd.add_markersticks(ax, metrics, markerstick_style=style, color_by=DEPTHS)
    assert style == {'marker': 'o', 'filled': True}  # caller dict untouched
    for ms in res.markersticks:
        fc = ms.marker.get_facecolors()[0]
        assert fc[3] > 0  # filled marker has non-transparent face


def test_add_markersticks_multi_group_shared_colorbar_and_mismatch_warning():
    metrics = _mmd_metrics(include_neg=True)
    depths4 = [*DEPTHS, 40.0]
    fig, ax, _ = mmd.make_fig_axes(metrics)
    n_axes_before = len(fig.axes)

    r1 = mmd.add_markersticks(
        ax,
        metrics[:2],
        markerstick_style={'marker': 'o'},
        color_by=depths4[:2],
        color_label='Depth [m]',
        vmin=10.0,
        vmax=60.0,
    )
    assert len(fig.axes) == n_axes_before + 1

    # colorbar=False adds no extra axes
    r2 = mmd.add_markersticks(
        ax,
        metrics[2:],
        markerstick_style={'marker': 's'},
        color_by=depths4[2:],
        vmin=10.0,
        vmax=60.0,
        colorbar=False,
    )
    assert r2.colorbar is None
    assert len(fig.axes) == n_axes_before + 1

    # repeating colorbar=True with identical scale reuses existing colorbar cleanly
    r3 = mmd.add_markersticks(
        ax,
        metrics[:1],
        color_by=depths4[:1],
        color_label='Depth [m]',
        vmin=10.0,
        vmax=60.0,
    )
    assert r3.colorbar is r1.colorbar
    assert len(fig.axes) == n_axes_before + 1

    # repeating colorbar=True with a different scale warns and replaces instead of stacking
    with pytest.warns(UserWarning, match='Replacing existing colorbar'):
        r4 = mmd.add_markersticks(
            ax,
            metrics[:2],
            color_by=depths4[:2],
            color_label='Other',
            vmin=0.0,
            vmax=100.0,
        )
    assert r4.colorbar is not r1.colorbar
    assert len(fig.axes) == n_axes_before + 1


def test_add_markersticks_custom_norm_cax_and_generic_polar_axes():
    metrics = _mmd_metrics()
    fig, ax, _ = mmd.make_fig_axes(metrics)
    cax = fig.add_axes((0.15, 0.04, 0.7, 0.02))
    bnorm = BoundaryNorm([0, 20, 40, 60], matplotlib.colormaps['viridis'].N)
    res = mmd.add_markersticks(
        ax,
        metrics,
        color_by=DEPTHS,
        norm=bnorm,
        cax=cax,
        colorbar_kwargs={'orientation': 'horizontal'},
    )
    assert res.colorbar is not None
    assert res.colorbar.ax is cax

    # norm + vmin/vmax raises
    with pytest.raises(ValueError, match='Cannot pass vmin or vmax together with norm'):
        mmd.add_markersticks(ax, metrics, color_by=DEPTHS, norm=bnorm, vmin=0.0)

    # generic user-created polar axes falls back to fig.colorbar(ax=ax)
    fig_gen = plt.figure(figsize=(6, 6))
    ax_gen = fig_gen.add_subplot(projection='polar')
    ax_gen.set_thetamin(-45)
    ax_gen.set_thetamax(225)
    ax_gen.set_ylim(0, np.sqrt(2))
    res_gen = mmd.add_markersticks(ax_gen, metrics, color_by=DEPTHS, color_label='Depth [m]')
    assert res_gen.colorbar is not None
    assert res_gen.colorbar.ax in fig_gen.axes


def test_add_markersticks_constant_color_values():
    metrics = _mmd_metrics()
    _fig, ax, _ = mmd.make_fig_axes(metrics)
    res = mmd.add_markersticks(ax, metrics, color_by=[25.0, 25.0, 25.0], color_label='Const')
    assert res.mappable is not None and res.colorbar is not None
    # matplotlib expands a degenerate vmin==vmax norm around the value when drawing a colorbar
    assert res.mappable.norm.vmin <= 25.0 <= res.mappable.norm.vmax
    colors = [to_rgba(ms.stick.get_color()) for ms in res.markersticks]
    assert colors[0] == colors[1] == colors[2]


@pytest.mark.parametrize('outer_ring', [False, True])
def test_colorbar_position_within_figure_and_below_grayscale_bar(outer_ring):
    metrics = _mmd_metrics(include_neg=outer_ring)
    _fig, ax, _, artists = mmd.make_fig_axes(metrics, outer_ring=outer_ring, return_artists=True)
    res = mmd.add_markersticks(
        ax,
        metrics,
        color_by=[*DEPTHS, 40.0] if outer_ring else DEPTHS,
        color_label='Depth [m]',
    )
    assert res.colorbar is not None
    cb_pos = res.colorbar.ax.get_position()
    gs_pos = artists['grayscale_bar_ax'].get_position()
    assert 0.0 < cb_pos.x0 < cb_pos.x1 < 1.0
    assert 0.0 < cb_pos.y0 < cb_pos.y1 < gs_pos.y0
    assert cb_pos.x0 == pytest.approx(gs_pos.x0)
    assert cb_pos.width == pytest.approx(gs_pos.width)


def test_label_info_variants_and_validation_are_atomic():
    metrics = _mmd_metrics()
    _fig, ax, _ = mmd.make_fig_axes(metrics)

    res = mmd.add_markersticks(
        ax,
        metrics,
        label_info=[
            'A01',
            {'text': 'B02', 'position': 'inside'},
            [{'text': 'C03'}, {'text': 'extra', 'position': 'beside'}],
        ],
    )
    assert [len(ms.labels) for ms in res.markersticks] == [1, 1, 2]

    # validation fails atomically without drawing partial artists
    _fig2, ax2, _ = mmd.make_fig_axes(metrics, outer_ring=False)
    before = len(ax2.collections) + len(ax2.lines)
    with pytest.raises(ValueError, match='outside a diagram without the outer ring'):
        mmd.add_markersticks(ax2, _mmd_metrics(include_neg=True))
    assert len(ax2.collections) + len(ax2.lines) == before

    with pytest.raises(TypeError, match='label_info must be None or a sequence'):
        mmd.add_markersticks(ax2, metrics, label_info='A01')
    with pytest.raises(ValueError, match='label_info length'):
        mmd.add_markersticks(ax2, metrics, label_info=['A01'])
    assert len(ax2.collections) + len(ax2.lines) == before


def test_adjust_markerstick_labels_accepts_markersticks_directly_and_in_list():
    metrics = _mmd_metrics()
    _fig, ax, _ = mmd.make_fig_axes(metrics)
    r1 = mmd.add_markersticks(ax, metrics[:2], label_info=STNS[:2], color_by=DEPTHS[:2])
    r2 = mmd.add_markersticks(
        ax, metrics[2:], label_info=STNS[2:], color_by=DEPTHS[2:], colorbar=False
    )
    moved_single = mmd.adjust_markerstick_labels(ax, r1)
    assert isinstance(moved_single, list)
    moved_both = mmd.adjust_markerstick_labels(ax, [r1, r2])
    assert isinstance(moved_both, list)


# --- Taylor diagram add_markersticks() -----------------------------------------------------


@pytest.mark.parametrize('left_quadrant', [False, True])
def test_taylor_add_markersticks_with_colorbar(left_quadrant):
    metrics = _taylor_metrics(include_neg=left_quadrant)
    depths = [*DEPTHS, 40.0] if left_quadrant else DEPTHS
    fig, ax, _ = taylor.make_fig_axes(metrics, left_quadrant=left_quadrant)
    res = taylor.add_markersticks(
        ax,
        metrics,
        label_info=[*STNS, 'D04'] if left_quadrant else STNS,
        color_by=depths,
        color_label='Depth [m]',
        cmap='viridis',
    )
    assert isinstance(res, MarkerSticks)
    assert len(res.markersticks) == len(metrics)
    assert res.mappable is not None and res.colorbar is not None
    assert res.colorbar.ax in fig.axes
    cb_pos = res.colorbar.ax.get_position()
    assert 0.0 < cb_pos.x0 < cb_pos.x1 < 1.0
    assert 0.0 < cb_pos.y0 < cb_pos.y1 < 0.2


def test_taylor_add_markersticks_validation():
    _fig, ax_mmd, _ = mmd.make_fig_axes([])
    with pytest.raises(ValueError, match='taylor.make_fig_axes'):
        taylor.add_markersticks(ax_mmd, _taylor_metrics())

    metrics_neg = _taylor_metrics(include_neg=True)
    _fig2, ax_t, _ = taylor.make_fig_axes(_taylor_metrics(), left_quadrant=False)
    before = len(ax_t.collections) + len(ax_t.lines)
    with pytest.raises(ValueError, match='outside a diagram without the left quadrant'):
        taylor.add_markersticks(ax_t, metrics_neg)
    assert len(ax_t.collections) + len(ax_t.lines) == before
