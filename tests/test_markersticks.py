"""Tests for add_markersticks() and colorbar support (multimetric and Taylor diagrams)."""

import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import BoundaryNorm, Normalize, to_rgba

import multimetricdiagram as mmd
from multimetricdiagram._colormaps import resolve_cmap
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

    # mapping input {label: metrics_dict} uses keys as default labels when label_info is None
    _fig2, ax2, _ = mmd.make_fig_axes(metrics)
    res2 = mmd.add_markersticks(ax2, dict(zip(STNS, metrics)))
    assert len(res2.markersticks) == 3
    assert all(len(ms.labels) == 1 for ms in res2.markersticks)

    # explicit label_info overrides mapping keys, and numpy array labels are accepted
    _fig3, ax3, _ = mmd.make_fig_axes(metrics)
    res3 = mmd.add_markersticks(ax3, dict(zip(STNS, metrics)), label_info=[None, None, None])
    assert all(len(ms.labels) == 0 for ms in res3.markersticks)
    res4 = mmd.add_markersticks(ax3, metrics, label_info=np.array(STNS))
    assert all(len(ms.labels) == 1 for ms in res4.markersticks)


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
    assert res.colorbar.ax.get_title() == 'Depth [m]'
    assert res.mappable.norm.vmin == pytest.approx(12.0)
    assert res.mappable.norm.vmax == pytest.approx(52.0)

    cmap = matplotlib.colormaps['viridis']
    norm = Normalize(vmin=12.0, vmax=52.0)
    for ms, d in zip(res.markersticks, DEPTHS):
        expected_rgb = to_rgba(cmap(norm(d)))[:3]
        assert tuple(to_rgba(ms.stick.get_color())[:3]) == pytest.approx(expected_rgb)

    # color_by metric key infers colorbar label automatically, and default cmap is brightovergray
    _fig2, ax2, _ = mmd.make_fig_axes(metrics)
    res2 = mmd.add_markersticks(ax2, metrics, color_by='DIAS')
    assert res2.colorbar is not None
    assert res2.colorbar.ax.get_title() == 'DIAS'
    assert res2.mappable.cmap.name == 'brightovergray'
    assert res2.colorbar.alpha == pytest.approx(res2.markersticks[0].marker.get_alpha())

    # colorblind-friendlier colormap and explicit Colormap instance both work
    _fig3, ax3, _ = mmd.make_fig_axes(metrics)
    res3 = mmd.add_markersticks(
        ax3,
        metrics,
        color_by=np.array(DEPTHS),
        cmap='brightovergray_colorblindfriendlier',
        markerstick_style={'alpha': 0.85},
    )
    assert res3.mappable.cmap.name == 'brightovergray_colorblindfriendlier'
    assert res3.colorbar.alpha == pytest.approx(0.85)

    _fig4, ax4, _ = mmd.make_fig_axes(metrics)
    res4 = mmd.add_markersticks(ax4, metrics, color_by='DIAS', cmap=matplotlib.colormaps['plasma'])
    assert res4.mappable.cmap.name == 'plasma'


def test_resolve_cmap_reversed_and_optional_colorcet(monkeypatch):
    rev = resolve_cmap('brightovergray_r')
    fwd = resolve_cmap('brightovergray')
    assert rev(0.0) == pytest.approx(fwd(1.0))

    # unknown name raises KeyError whether or not colorcet is available
    with pytest.raises(KeyError):
        resolve_cmap('no_such_colormap_xyz')

    # optional colorcet support when installed
    try:
        import colorcet  # noqa: F401
    except ImportError:
        pass
    else:
        assert resolve_cmap('fire').name == 'fire'
        assert resolve_cmap('fire_r').name == 'fire_r'
        assert resolve_cmap('cet_rainbow') is not None

    # helpful KeyError when colorcet is not installed
    monkeypatch.setitem(sys.modules, 'colorcet', None)
    with pytest.raises(KeyError, match='install colorcet'):
        resolve_cmap('no_such_colormap_xyz')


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

    # colorbar=False with a different scale warns so mismatched second groups are caught
    with pytest.warns(UserWarning, match='does not match the existing colorbar'):
        mmd.add_markersticks(
            ax,
            metrics[2:],
            color_by=depths4[2:],
            colorbar=False,
        )

    # two BoundaryNorms with same endpoints but different interior bins count as different scales
    _fig_b, ax_b, _ = mmd.make_fig_axes(metrics)
    n_b_before = len(_fig_b.axes)
    b1 = BoundaryNorm([0, 20, 60], 2)
    b2 = BoundaryNorm([0, 40, 60], 2)
    mmd.add_markersticks(ax_b, metrics[:2], color_by=depths4[:2], norm=b1, color_label='Depth')
    with pytest.warns(UserWarning, match='Replacing existing colorbar'):
        mmd.add_markersticks(ax_b, metrics[2:], color_by=depths4[2:], norm=b2, color_label='Depth')
    assert len(_fig_b.axes) == n_b_before + 1


def test_add_markersticks_color_steps_and_nan_handling():
    metrics = _mmd_metrics()
    _fig, ax, _ = mmd.make_fig_axes(metrics)

    # color_steps=True follows grayscale bar box count (20 by default)
    r_auto = mmd.add_markersticks(ax, metrics, color_by=DEPTHS, color_steps=True)
    assert isinstance(r_auto.mappable.norm, BoundaryNorm)
    assert len(r_auto.mappable.norm.boundaries) == 21
    assert r_auto.mappable.cmap.N == 20

    # custom vd_steps changes the box count followed by color_steps=True
    _fig_v, ax_v, _ = mmd.make_fig_axes(metrics, vdcc_info={'vd_steps': np.linspace(0, 1, 6)})
    r_custom_vd = mmd.add_markersticks(ax_v, metrics, color_by=DEPTHS, color_steps=True)
    assert r_custom_vd.mappable.cmap.N == 10

    # integer color_steps and constant values
    _fig_n, ax_n, _ = mmd.make_fig_axes(metrics)
    r_int = mmd.add_markersticks(
        ax_n,
        metrics,
        color_by=[25.0, 25.0, 25.0],
        cmap='brightovergray_colorblindfriendlier',
        color_steps=6,
    )
    assert r_int.mappable.cmap.N == 6
    assert len(r_int.mappable.norm.boundaries) == 7

    # color_steps validation
    with pytest.raises(ValueError, match='color_steps must be'):
        mmd.add_markersticks(ax_n, metrics, color_by=DEPTHS, color_steps=0)
    with pytest.raises(ValueError, match='Cannot pass color_steps together with norm'):
        mmd.add_markersticks(ax_n, metrics, color_by=DEPTHS, norm=Normalize(0, 100), color_steps=5)

    # NaN in color_by warns and draws in 'black' for both continuous and stepped colors
    for steps in (None, 5):
        _fig_nan, ax_nan, _ = mmd.make_fig_axes(metrics)
        with pytest.warns(UserWarning, match='non-finite value'):
            r_nan = mmd.add_markersticks(
                ax_nan,
                metrics,
                color_by=[12.0, np.nan, 52.0],
                color_steps=steps,
            )
        nan_rgb = tuple(to_rgba(r_nan.markersticks[1].stick.get_color())[:3])
        assert nan_rgb == pytest.approx(to_rgba('black')[:3])
        top_rgb = tuple(to_rgba(r_nan.markersticks[2].stick.get_color())[:3])
        assert nan_rgb != pytest.approx(top_rgb)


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
    r1 = mmd.add_markersticks(
        ax, metrics[:2], label_info=STNS[:2], color_by=DEPTHS[:2], vmin=10.0, vmax=60.0
    )
    r2 = mmd.add_markersticks(
        ax,
        metrics[2:],
        label_info=STNS[2:],
        color_by=DEPTHS[2:],
        vmin=10.0,
        vmax=60.0,
        colorbar=False,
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
        color_steps=True,
    )
    assert isinstance(res, MarkerSticks)
    assert len(res.markersticks) == len(metrics)
    assert res.mappable is not None and res.colorbar is not None
    assert res.mappable.cmap.N == 20
    assert res.colorbar.ax in fig.axes
    assert res.colorbar.ax.get_title() == 'Depth [m]'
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
