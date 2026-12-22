"""Tests for the optional interactive Bokeh backend (mmd.bokeh and mmd.bokeh.alt.taylor)."""

import sys

import numpy as np
import pytest

pytest.importorskip('bokeh')

from bokeh.models import ColorBar, HoverTool, Legend

import multimetricdiagram as mmd
from multimetricdiagram import bokeh as mmd_bokeh
from multimetricdiagram.bokeh.alt import taylor as bokeh_taylor
from multimetricdiagram.bokeh.figure import get_figure_options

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
    return [bokeh_taylor.calculate_metrics(mod, OBS, patternonly=patternonly) for mod in mods]


# --- multimetricdiagram.bokeh --------------------------------------------------------------


def test_top_level_package_does_not_export_bokeh_eagerly():
    assert 'bokeh' not in mmd.__all__
    assert hasattr(mmd_bokeh, 'alt')
    assert hasattr(mmd_bokeh.alt, 'taylor')
    assert not hasattr(mmd_bokeh, 'taylor')


def test_make_figure_outer_ring_and_options():
    pos = _mmd_metrics()
    both = _mmd_metrics(include_neg=True)

    fig_blank = mmd_bokeh.make_figure([])
    assert get_figure_options(mmd_bokeh.get_polar_figure(fig_blank))['outer_ring'] is True

    fig_pos = mmd_bokeh.make_figure(pos)
    polar_pos = mmd_bokeh.get_polar_figure(fig_pos)
    assert get_figure_options(polar_pos)['outer_ring'] is False
    assert get_figure_options(polar_pos)['r_max'] == pytest.approx(1.0)

    fig_both = mmd_bokeh.make_figure(both)
    polar_both = mmd_bokeh.get_polar_figure(fig_both)
    assert get_figure_options(polar_both)['outer_ring'] is True
    assert get_figure_options(polar_both)['r_max'] == pytest.approx(np.sqrt(2.0))

    fig_no_bar = mmd_bokeh.make_figure(
        pos, show_grayscale_bar=False, show_cc_caption=True, width=480, height=480
    )
    assert fig_no_bar is mmd_bokeh.get_polar_figure(fig_no_bar)

    with pytest.raises(ValueError, match='width and height'):
        mmd_bokeh.make_figure(pos, width=0)
    with pytest.raises(ValueError, match='fontsize'):
        mmd_bokeh.make_figure(pos, fontsize=0)
    with pytest.raises(TypeError, match='make_figure'):
        mmd_bokeh.get_polar_figure(object())


def test_add_markersticks_and_single_markerstick_with_outer_ring_check():
    pos = _mmd_metrics()
    both = _mmd_metrics(include_neg=True)

    fig1 = mmd_bokeh.make_figure(pos)
    res = mmd_bokeh.add_markersticks(
        fig1,
        pos,
        labels=STNS,
        group='Surface',
        markerstick_style={'marker': 's', 'color': 'b', 'linestyle': '--', 'linewidth': 2},
        hover_data={'Depth [m]': DEPTHS},
    )
    assert len(res.source.data['x0']) == 3
    assert res.colormap is None

    # negative CC rejected on outer_ring=False figure
    with pytest.raises(ValueError, match='outside a diagram without the outer ring'):
        mmd_bokeh.add_markerstick(fig1, both[-1], label='D04')

    # allowed on outer_ring=True figure
    fig2 = mmd_bokeh.make_figure(both)
    single = mmd_bokeh.add_markerstick(
        fig2,
        both[-1],
        label='D04',
        group='Single',
        markerstick_style={'marker': '^', 'color': 'g'},
        hover_data={'Depth [m]': 40.0},
    )
    assert len(single.source.data['x0']) == 1

    # dict metrics input uses keys as labels by default
    res_dict = mmd_bokeh.add_markersticks(fig2, dict(zip(STNS, pos)))
    assert list(res_dict.source.data['label']) == STNS


def test_bokeh_color_by_shared_colormap_and_save(tmp_path):
    metrics = _mmd_metrics(include_neg=True)
    depths4 = [*DEPTHS, 40.0]
    fig = mmd_bokeh.make_figure(metrics, title='Colored')
    polar = mmd_bokeh.get_polar_figure(fig)

    cmap = mmd_bokeh.make_colormap(min(depths4), max(depths4), palette='turbo', label='Depth [m]')
    r1 = mmd_bokeh.add_markersticks(
        fig,
        metrics[:2],
        labels=['A01', 'B02'],
        group='Group 1',
        markerstick_style={'marker': 'o', 'filled': True},
        color_by=depths4[:2],
        colormap=cmap,
    )
    r2 = mmd_bokeh.add_markersticks(
        fig,
        metrics[2:],
        labels=['C03', 'D04'],
        group='Group 2',
        markerstick_style={'marker': 's'},
        color_by=depths4[2:],
        colormap=cmap,
    )
    assert r1.colormap is cmap and r2.colormap is cmap
    gray_bar = get_figure_options(polar)['gray_bar']
    colorbars = [item for item in gray_bar.below if isinstance(item, ColorBar)]
    assert len(colorbars) == 1  # shared colormap attaches only one horizontal colorbar below bar
    assert colorbars[0].orientation == 'horizontal'
    legends = [item for item in polar.above if isinstance(item, Legend)]
    assert len(legends) == 1 and len(legends[0].items) == 2

    # color_by metric key with auto colormap (default palette is 'brightovergray')
    fig_auto = mmd_bokeh.make_figure(metrics)
    r_auto = mmd_bokeh.add_markersticks(fig_auto, metrics, color_by='DIAS')
    assert r_auto.colormap is not None and r_auto.colormap.label == 'DIAS'
    assert len(r_auto.colormap.palette) == 256
    assert r_auto.colormap.mapper.nan_color == 'black'
    auto_bar = get_figure_options(mmd_bokeh.get_polar_figure(fig_auto))['gray_bar']
    auto_cb = [item for item in auto_bar.below if isinstance(item, ColorBar)]
    assert len(auto_cb) == 1 and auto_cb[0].scale_alpha == pytest.approx(0.6)

    # stepped colors (True -> 20 steps, int -> exact count) and colorblind-friendlier + '_r'
    cm_auto_steps = mmd_bokeh.make_colormap(0, 100, color_steps=True)
    assert len(cm_auto_steps.palette) == 20
    cm_6 = mmd_bokeh.make_colormap(
        0, 100, palette='brightovergray_colorblindfriendlier_r', color_steps=6
    )
    assert len(cm_6.palette) == 6
    with pytest.raises(ValueError, match='color_steps must be'):
        mmd_bokeh.make_colormap(0, 100, color_steps=0)

    # NaN in color_by emits UserWarning and sanitizes inf to NaN for nan_color='black'
    fig_nan = mmd_bokeh.make_figure(metrics)
    with pytest.warns(UserWarning, match='non-finite value'):
        r_nan = mmd_bokeh.add_markersticks(
            fig_nan, metrics, color_by=[10.0, np.nan, np.inf, 50.0], color_steps=5
        )
    assert np.isnan(r_nan.source.data['_color_value'][1])
    assert np.isnan(r_nan.source.data['_color_value'][2])
    assert r_nan.colormap.mapper.nan_color == 'black'

    # HTML export
    out_cdn = mmd_bokeh.save(fig, tmp_path / 'plot_cdn.html', title='Test CDN')
    assert out_cdn.exists() and '<html' in out_cdn.read_text(encoding='utf-8').lower()

    # colormap validation
    with pytest.raises(ValueError, match='Unknown palette'):
        mmd_bokeh.make_colormap(0, 1, palette='no_such_palette_xyz')
    with pytest.raises(ValueError, match='vmin must be <= vmax'):
        mmd_bokeh.make_colormap(5, 1)
    cm_const = mmd_bokeh.make_colormap(10, 10, palette=['#000000', '#ffffff'])
    assert cm_const.mapper.low < 10.0 < cm_const.mapper.high


def test_bokeh_mmd_patternonly():
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    biased = mmd.calculate_metrics(obs + 1.5, obs)
    pat = mmd.calculate_metrics(obs + 1.5, obs, patternonly=True)

    fig_po = mmd_bokeh.make_figure([pat], patternonly=True)
    polar_po = mmd_bokeh.get_polar_figure(fig_po)
    assert get_figure_options(polar_po)['patternonly'] is True
    res_po = mmd_bokeh.add_markersticks(fig_po, [pat], labels=['A'], group='Pattern only')
    assert res_po.sticks.visible is False

    # patternonly=True rejects MB != 0 in both make_figure() and add_markersticks()
    with pytest.raises(ValueError, match='patternonly=True'):
        mmd_bokeh.make_figure([biased], patternonly=True)
    with pytest.raises(ValueError, match='pattern-only'):
        mmd_bokeh.add_markersticks(fig_po, [biased])

    # non-patternonly diagram warns for MB == 0 and mentions make_figure(patternonly=True)
    fig_norm = mmd_bokeh.make_figure([pat])
    with pytest.warns(UserWarning, match=r'make_figure\(patternonly=True\)'):
        mmd_bokeh.add_markersticks(fig_norm, [pat])


# --- multimetricdiagram.bokeh.alt.taylor ---------------------------------------------------


@pytest.mark.parametrize('left_quadrant', [False, True])
def test_bokeh_taylor_make_figure_and_markersticks(left_quadrant, tmp_path):
    metrics = _taylor_metrics(include_neg=left_quadrant)
    depths = [*DEPTHS, 40.0] if left_quadrant else DEPTHS
    labels = [*STNS, 'D04'] if left_quadrant else STNS

    fig = bokeh_taylor.make_figure(metrics, left_quadrant=left_quadrant, title='Taylor', width=600)
    res = bokeh_taylor.add_markersticks(
        fig,
        metrics,
        labels=labels,
        group='Models',
        markerstick_style={'marker': 'o'},
        color_by=depths,
        color_label='Depth [m]',
        palette='viridis',
    )
    assert len(res.source.data['x0']) == len(metrics)
    assert res.colormap is not None

    out = bokeh_taylor.save(fig, tmp_path / f'taylor_{left_quadrant}.html')
    assert out.exists() and out.stat().st_size > 100


def test_bokeh_taylor_auto_left_quadrant_patternonly_and_unnormalized():
    pos = _taylor_metrics()
    both = _taylor_metrics(include_neg=True)
    pat = _taylor_metrics(patternonly=True)

    # automatic left_quadrant choice matches matplotlib
    fig_pos = bokeh_taylor.make_figure(pos)
    with pytest.raises(ValueError, match='outside a diagram without the left quadrant'):
        bokeh_taylor.add_markerstick(fig_pos, both[-1], label='D04')

    fig_pat = bokeh_taylor.make_figure(pat, patternonly=True)
    res_pat = bokeh_taylor.add_markersticks(fig_pat, pat, labels=STNS, group='Pattern only')
    assert len(res_pat.source.data['x0']) == 3
    with pytest.raises(ValueError, match='patternonly=True'):
        bokeh_taylor.make_figure(pos, patternonly=True)

    # non-patternonly Taylor diagram warns for MB == 0 and mentions make_figure(patternonly=True)
    fig_t_norm = bokeh_taylor.make_figure(pat)
    with pytest.warns(UserWarning, match=r'make_figure\(patternonly=True\)'):
        bokeh_taylor.add_markersticks(fig_t_norm, pat)

    osd = float(pos[0]['OSD'])
    fig_unnorm = bokeh_taylor.make_figure(
        pos, normalized=False, units='degC', osd=osd, left_quadrant=False
    )
    res_unnorm = bokeh_taylor.add_markerstick(fig_unnorm, pos[0], label='A01')
    assert len(res_unnorm.source.data['x0']) == 1

    # wrong figure type raises TypeError
    mmd_fig = mmd_bokeh.make_figure([])
    with pytest.raises(TypeError, match='bokeh.alt.taylor.make_figure'):
        bokeh_taylor.add_markersticks(mmd_fig, pos)

    assert 'multimetricdiagram.bokeh.alt.taylor' in sys.modules


def test_bokeh_edge_cases_and_validation():
    import matplotlib as mpl
    from bokeh.layouts import column as bokeh_column
    from bokeh.plotting import figure as bokeh_figure

    pos_metrics = _mmd_metrics(include_neg=False)
    pat_metrics = [
        mmd.calculate_metrics(
            np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.1, 2.9, 4.0]), patternonly=True
        )
    ]

    # tall + wide frame aspect ratios, explicit fontsize/tools, 1-ring & 2-ring CC captions
    fig_tall = mmd_bokeh.make_figure(
        pos_metrics, outer_ring=False, width=400, height=700, show_cc_caption=True, tools='pan'
    )
    assert mmd_bokeh.get_polar_figure(fig_tall).frame_height == 700
    fig_wide = mmd_bokeh.make_figure(
        pos_metrics, outer_ring=True, width=700, height=400, fontsize=12, show_cc_caption=True
    )
    assert mmd_bokeh.get_polar_figure(fig_wide).frame_width == 700
    plain = bokeh_figure()
    assert mmd_bokeh.get_polar_figure(bokeh_column(plain)) is plain

    with pytest.raises(ValueError, match='fontsize'):
        mmd_bokeh.make_figure(pos_metrics, fontsize=0)

    # Colormap instance, Bokeh palette (continuous & stepped), hex sequence + steps (incl. 1)
    cm_mpl = mmd_bokeh.make_colormap(0, 1, palette=mpl.colormaps['viridis'], color_steps=4)
    assert len(cm_mpl.palette) == 4
    cm_bokeh = mmd_bokeh.make_colormap(0, 1, palette='Viridis256')
    assert cm_bokeh.palette == 'Viridis256'
    cm_bokeh_step = mmd_bokeh.make_colormap(0, 1, palette='Viridis256', color_steps=5)
    assert len(cm_bokeh_step.palette) == 5
    cm_seq_1 = mmd_bokeh.make_colormap(
        0, 1, palette=['#111111', '#888888', '#ffffff'], color_steps=1
    )
    assert cm_seq_1.palette == ['#888888']
    with pytest.raises(ValueError, match='finite'):
        mmd_bokeh.make_colormap(np.nan, 1.0)

    # sequence line_dash, Matplotlib colors ('0.3', 'C0', 'tab:blue'), facecolors over filled=True,
    # facecolors='none' -> None fill, and color_by='RMSD' added to hover tooltips when not shown
    fig_po = mmd_bokeh.make_figure(pat_metrics, patternonly=True)
    res_po = mmd_bokeh.add_markersticks(
        fig_po,
        pat_metrics,
        labels=['A'],
        group='Colored Pattern',
        color_by='RMSD',
        markerstick_style={'line_dash': [4, 2], 'facecolor': 'tab:blue', 'filled': True},
    )
    polar_po = mmd_bokeh.get_polar_figure(fig_po)
    po_hover = [
        t
        for t in polar_po.tools
        if isinstance(t, HoverTool) and res_po.markers in (t.renderers or [])
    ]
    assert len(po_hover) == 1
    assert ('RMSD', '@_color_value{0.000}') in po_hover[0].tooltips
    res_none = mmd_bokeh.add_markersticks(
        fig_tall,
        pos_metrics,
        markerstick_style={'color': '0.3', 'marker': 'o', 'facecolors': 'none', 'filled': True},
    )
    assert res_none.markers.glyph.fill_color is None
    mmd_bokeh.add_markersticks(
        fig_tall,
        pos_metrics,
        markerstick_style={'color': '0.3', 'marker': 'o', 'facecolors': 'C0', 'filled': True},
    )

    # unsupported markerstick_style keys and unsupported markers raise ValueError
    with pytest.raises(ValueError, match='not supported by Bokeh backend'):
        mmd_bokeh.add_markersticks(fig_tall, pos_metrics, markerstick_style={'zorder': 5})
    with pytest.raises(ValueError, match='not supported by the Bokeh backend'):
        mmd_bokeh.add_markersticks(fig_tall, pos_metrics, markerstick_style={'marker': '>'})

    # labels, hover_data, and single-markerstick input validation
    with pytest.raises(TypeError, match='labels must be a sequence'):
        mmd_bokeh.add_markersticks(fig_tall, pos_metrics, labels='ABC')
    with pytest.raises(ValueError, match='labels length'):
        mmd_bokeh.add_markersticks(fig_tall, pos_metrics, labels=['only_one'])
    with pytest.raises(TypeError, match='hover_data must be a mapping'):
        mmd_bokeh.add_markersticks(fig_tall, pos_metrics, hover_data=['bad'])
    with pytest.raises(ValueError, match='hover_data'):
        mmd_bokeh.add_markersticks(fig_tall, pos_metrics, hover_data={'d': [1.0]})
    with pytest.raises(TypeError, match='metrics must be a dict'):
        mmd_bokeh.add_markerstick(fig_tall, 'not_a_dict')

    # Taylor validation edge cases
    taylor_pos = _taylor_metrics()
    with pytest.raises(ValueError, match='width and height'):
        bokeh_taylor.make_figure(taylor_pos, width=0)
    with pytest.raises(TypeError, match='patternonly must be a bool'):
        bokeh_taylor.make_figure(taylor_pos, patternonly='yes')
    t_fig = bokeh_taylor.make_figure(taylor_pos)
    with pytest.raises(TypeError, match='metrics must be a dict'):
        bokeh_taylor.add_markerstick(t_fig, 'not_a_dict')
