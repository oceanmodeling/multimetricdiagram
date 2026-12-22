"""Interactive Bokeh Taylor diagram backend (multimetricdiagram.bokeh.alt.taylor)."""

from collections.abc import Mapping, Sequence
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from bokeh.models import (  # pylint: disable=import-error
    ColumnDataSource,
    HoverTool,
    Label,
)
from matplotlib.colors import Colormap

from ..._geometry import (
    check_patternonly_metrics,
    nice_radius_ticks,
    resolve_left_quadrant,
    resolve_taylor_scale,
    taylor_markerstick_geometry,
)
from ...alt.taylor.metrics import calculate_metrics
from ...markerstick import _warn_if_zero_bias
from ..figure import _create_blank_canvas, _resolve_fontsize
from ..markerstick import (
    BokehColorMap,
    BokehMarkerSticks,
    _normalize_bokeh_metrics,
    _render_markersticks,
    make_colormap,
    save,
)

__all__ = [  # noqa: RUF022 (kept in workflow order)
    'calculate_metrics',
    'make_figure',
    'add_markersticks',
    'add_markerstick',
    'make_colormap',
    'save',
    'BokehColorMap',
    'BokehMarkerSticks',
]

_CC_TICKS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
_TAYLOR_OPTIONS: WeakKeyDictionary[Any, dict[str, Any]] = WeakKeyDictionary()

_TAYLOR_CDS_KEYS = (
    'MSDonOSD',
    'RMSDonOSD',
    'URMSDonOSD',
    'MBonOSD',
    'CC',
    'MSD',
    'OSD',
    'RMSD',
    'URMSD',
    'MB',
    'n',
)


def make_figure(
    metrics: Sequence[Mapping[str, Any]],
    *,
    left_quadrant: bool | None = None,
    normalized: bool = True,
    units: str | None = None,
    osd: float | None = None,
    r_max: float | None = None,
    patternonly: bool = False,
    width: int = 640,
    height: int | None = None,
    title: str | None = None,
    fontsize: int | None = None,
    hover_grid: bool = True,
    tools: str | list[Any] | None = None,
    active_scroll: str | None = 'auto',
) -> Any:
    """
    Create an interactive 1:1 Bokeh Taylor diagram figure.

    Args:
        metrics: List or tuple of taylor.calculate_metrics() dicts ([] for a blank diagram with
            both quadrants).
        left_quadrant: Whether to draw the left quadrant (CC < 0): None (default, automatic:
            draw if metrics is empty or any dict has CC < 0), True (always), or False (right
            quadrant only, CC >= 0).
        normalized: True (default, radii in units of OSD) or False (data units; requires units
            and osd, and r_max if metrics is empty).
        units: Unit string when normalized=False.
        osd: Observation standard deviation when normalized=False.
        r_max: Optional outer radius; None chooses the first round tick fitting metrics.
        patternonly: True for zero-bias metrics from calculate_metrics(patternonly=True).
        width: Frame width in pixels (default 640).
        height: Optional frame height in pixels; defaults to exact 1:1 aspect ratio.
        title: Optional figure title.
        fontsize: Font size in pixels; None (default) scales proportionally with width.
        hover_grid: Whether to attach hover tooltips to CC, MSD and RMSD gridlines.
        tools: Optional Bokeh tools specification.
        active_scroll: Active scroll tool ('auto' enables WheelZoomTool).

    Returns:
        Bokeh Figure.
    """
    if width <= 0 or (height is not None and height <= 0):
        raise ValueError(f'width and height must be > 0, got ({width}, {height})')
    resolved_font = _resolve_fontsize(fontsize, width)
    if not isinstance(patternonly, (bool, np.bool_)):
        raise TypeError(f'patternonly must be a bool, got {patternonly!r}')

    has_left_quadrant = resolve_left_quadrant(left_quadrant, metrics)
    if patternonly:
        check_patternonly_metrics(metrics)
    star_r, resolved_r_max = resolve_taylor_scale(normalized, units, osd, r_max, metrics)

    if has_left_quadrant:
        x_bounds = (-1.18 * resolved_r_max, 1.18 * resolved_r_max)
        y_bounds = (-0.24 * resolved_r_max, 1.22 * resolved_r_max)
    else:
        x_bounds = (-0.22 * resolved_r_max, 1.18 * resolved_r_max)
        y_bounds = (-0.20 * resolved_r_max, 1.18 * resolved_r_max)

    p, _frame_width = _create_blank_canvas(
        x_bounds,
        y_bounds,
        width=width,
        height=height,
        tools=tools,
        active_scroll=active_scroll,
        name='mmd_taylor',
        title=title,
    )

    msd_ticks = nice_radius_ticks(resolved_r_max)
    step = float(msd_ticks[1] - msd_ticks[0]) if len(msd_ticks) > 1 else resolved_r_max / 4.0
    farthest = (
        star_r + resolved_r_max if has_left_quadrant else float(np.hypot(star_r, resolved_r_max))
    )
    rmsd_radii = step * np.arange(1, int(farthest / step * (1.0 + 1e-9)) + 1)

    grid_renderers = _draw_taylor_grid(
        p,
        left_quadrant=has_left_quadrant,
        star_r=star_r,
        r_max=resolved_r_max,
        msd_ticks=msd_ticks,
        rmsd_radii=rmsd_radii,
        normalized=bool(normalized),
        patternonly=bool(patternonly),
    )
    if hover_grid:
        for renderer, tip_name in grid_renderers:
            p.add_tools(
                HoverTool(
                    renderers=[renderer],
                    tooltips=[(tip_name, '@label')],
                    line_policy='nearest',
                )
            )

    _draw_taylor_labels(
        p,
        left_quadrant=has_left_quadrant,
        normalized=bool(normalized),
        units=units,
        star_r=star_r,
        r_max=resolved_r_max,
        msd_ticks=msd_ticks,
        rmsd_radii=rmsd_radii,
        fontsize=resolved_font,
        patternonly=bool(patternonly),
    )

    p.scatter([star_r], [0.0], marker='star', size=14, fill_color='black', line_color='black')

    _TAYLOR_OPTIONS[p] = {
        'left_quadrant': has_left_quadrant,
        'normalized': bool(normalized),
        'osd': None if normalized else star_r,
        'star_r': star_r,
        'r_max': resolved_r_max,
        'patternonly': bool(patternonly),
        'units': units,
    }
    return p


def add_markersticks(
    fig: Any,
    metrics: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    labels: Sequence[Any] | None = None,
    group: str | None = None,
    markerstick_style: Mapping[str, Any] | None = None,
    color_by: str | Sequence[float] | None = None,
    color_label: str | None = None,
    palette: str | Colormap | Sequence[str] = 'brightovergray',
    color_steps: int | bool | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colormap: BokehColorMap | None = None,
    hover_data: Mapping[str, Sequence[Any]] | None = None,
) -> BokehMarkerSticks:
    """Add a group of markersticks (or pattern-only markers) to a Bokeh Taylor diagram."""
    options = _TAYLOR_OPTIONS.get(fig)
    if options is None:
        raise TypeError(
            'fig must be a Bokeh figure returned by '
            'multimetricdiagram.bokeh.alt.taylor.make_figure()'
        )

    metrics_list, resolved_labels = _normalize_bokeh_metrics(metrics, labels)
    geoms = [
        taylor_markerstick_geometry(
            m,
            left_quadrant=options['left_quadrant'],
            normalized=options['normalized'],
            star_r=options['star_r'],
            patternonly=options['patternonly'],
            make_fn_name='make_figure',
        )
        for m in metrics_list
    ]
    for m in metrics_list:
        _warn_if_zero_bias(
            options['patternonly'], m['MBonOSD'], stacklevel=2, make_fn_name='make_figure'
        )
    if options['normalized']:
        metric_tooltips = [
            ('RMSD/OSD', '@RMSDonOSD{0.000}'),
            ('URMSD/OSD', '@URMSDonOSD{0.000}'),
            ('MB/OSD', '@MBonOSD{+0.000}'),
            ('MSD/OSD', '@MSDonOSD{0.000}'),
            ('CC', '@CC{0.000}'),
            ('n', '@n'),
        ]
    else:
        metric_tooltips = [
            ('RMSD', '@RMSD{0.000}'),
            ('URMSD', '@URMSD{0.000}'),
            ('MB', '@MB{+0.000}'),
            ('MSD', '@MSD{0.000}'),
            ('CC', '@CC{0.000}'),
            ('n', '@n'),
        ]
    if options['patternonly']:
        metric_tooltips = [t for t in metric_tooltips if not t[0].startswith(('RMSD', 'MB'))]
    return _render_markersticks(
        fig,
        metrics_list,
        geoms,
        resolved_labels=resolved_labels,
        cds_keys=_TAYLOR_CDS_KEYS,
        metric_tooltips=metric_tooltips,
        group=group,
        markerstick_style=markerstick_style,
        color_by=color_by,
        color_label=color_label,
        palette=palette,
        color_steps=color_steps,
        vmin=vmin,
        vmax=vmax,
        colormap=colormap,
        hover_data=hover_data,
        hide_sticks=options['patternonly'],
    )


def add_markerstick(
    fig: Any,
    metrics: Mapping[str, Any],
    *,
    label: Any | None = None,
    group: str | None = None,
    markerstick_style: Mapping[str, Any] | None = None,
    hover_data: Mapping[str, Any] | None = None,
) -> BokehMarkerSticks:
    """Add a single markerstick to a Bokeh Taylor diagram."""
    if not isinstance(metrics, Mapping):
        raise TypeError(f'metrics must be a dict, got {type(metrics).__name__}')
    return add_markersticks(
        fig,
        [metrics],
        labels=[label] if label is not None else None,
        group=group,
        markerstick_style=markerstick_style,
        hover_data={k: [v] for k, v in hover_data.items()} if hover_data is not None else None,
    )


def _fmt_ticks(values: list[float]) -> list[str]:
    decimals = max(len(f'{v:.10g}'.partition('.')[2]) for v in values)
    return [f'{v:.{decimals}f}' for v in values]


def _draw_taylor_grid(
    p: Any,
    *,
    left_quadrant: bool,
    star_r: float,
    r_max: float,
    msd_ticks: np.ndarray,
    rmsd_radii: np.ndarray,
    normalized: bool,
    patternonly: bool,
) -> list[tuple[Any, str]]:
    """Draw CC radials, MSD circles, clipped RMSD circles and solid black outer frame."""
    cc_vals = list(_CC_TICKS) + ([-c for c in _CC_TICKS] if left_quadrant else [])
    cc_xs = [[0.0, float(r_max * c)] for c in cc_vals]
    cc_ys = [[0.0, float(r_max * np.sin(np.arccos(c)))] for c in cc_vals]
    cc_cds = ColumnDataSource({'xs': cc_xs, 'ys': cc_ys, 'label': [f'{c:g}' for c in cc_vals]})
    r_cc = p.multi_line(
        'xs', 'ys', source=cc_cds, line_color='#808080', line_dash='dotted', line_width=0.9
    )

    theta = np.linspace(0.0, np.pi if left_quadrant else np.pi / 2.0, 240)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    inner_msd = [float(rho) for rho in msd_ticks if 0.0 < rho < r_max * (1.0 - 1e-9)]
    msd_xs = [rho * cos_t for rho in inner_msd]
    msd_ys = [rho * sin_t for rho in inner_msd]
    msd_labels = _fmt_ticks(inner_msd) if inner_msd else []
    msd_cds = ColumnDataSource({'xs': msd_xs, 'ys': msd_ys, 'label': msd_labels})
    r_msd = p.multi_line(
        'xs', 'ys', source=msd_cds, line_color='#808080', line_dash='dashed', line_width=0.8
    )

    rmsd_xs: list[np.ndarray] = []
    rmsd_ys: list[np.ndarray] = []
    kept_radii: list[float] = []
    for d in rmsd_radii:
        d_val = float(d)
        c_min = (r_max**2 - star_r**2 - d_val**2) / (2.0 * star_r * d_val)
        if c_min <= -1.0:
            continue
        t_min = 0.0 if c_min >= 1.0 else float(np.arccos(c_min))
        t_max = (
            float(np.arccos(-star_r / d_val))
            if not left_quadrant and d_val > star_r
            else float(np.pi)
        )
        if t_max <= t_min + 1e-9:
            continue
        t = np.linspace(t_min, t_max, 240)
        rmsd_xs.append(star_r + d_val * np.cos(t))
        rmsd_ys.append(d_val * np.sin(t))
        kept_radii.append(d_val)
    rmsd_cds = ColumnDataSource(
        {
            'xs': rmsd_xs,
            'ys': rmsd_ys,
            'label': _fmt_ticks(kept_radii) if kept_radii else [],
        }
    )
    r_rmsd = p.multi_line('xs', 'ys', source=rmsd_cds, line_color='#808080', line_width=0.8)

    p.line(r_max * cos_t, r_max * sin_t, line_color='black', line_width=1.6)
    x_left = -r_max if left_quadrant else 0.0
    p.line([x_left, r_max], [0.0, 0.0], line_color='black', line_width=1.0)
    if left_quadrant:
        p.line([0.0, 0.0], [0.0, r_max], line_color='#808080', line_dash='dotted', line_width=0.9)
    else:
        p.line([0.0, 0.0], [0.0, r_max], line_color='black', line_width=1.0)

    msd_tip = 'MSD/OSD' if normalized else 'MSD'
    if patternonly:
        rmsd_tip = 'URMSD/OSD' if normalized else 'URMSD'
    else:
        rmsd_tip = 'RMSD/OSD' if normalized else 'RMSD'
    return [(r_cc, 'CC'), (r_msd, msd_tip), (r_rmsd, rmsd_tip)]


def _draw_taylor_labels(
    p: Any,
    *,
    left_quadrant: bool,
    normalized: bool,
    units: str | None,
    star_r: float,
    r_max: float,
    msd_ticks: np.ndarray,
    rmsd_radii: np.ndarray,
    fontsize: int,
    patternonly: bool,
) -> None:
    """Draw axis tick labels, CC arc labels and axis titles."""
    font_str = f'{fontsize}px'
    tol = 1e-9 * r_max
    crossings = sorted(
        [(star_r - float(d), float(d)) for d in rmsd_radii if star_r - float(d) > tol]
        + [(star_r + float(d), float(d)) for d in rmsd_radii if star_r + float(d) <= r_max + tol]
    )
    all_vals = [float(v) for v in msd_ticks] + [d for _x, d in crossings]
    all_labels = _fmt_ticks(all_vals)
    msd_labels = all_labels[: len(msd_ticks)]
    rmsd_labels = all_labels[len(msd_ticks) :]

    for (x_pos, _d), lbl in zip(crossings, rmsd_labels):
        p.add_layout(
            Label(
                x=x_pos,
                y=0.0,
                text=lbl,
                text_font_size=font_str,
                text_color='black',
                text_align='center',
                text_baseline='top',
                y_offset=-6,
            )
        )

    if left_quadrant:
        for rho, lbl in zip(msd_ticks, msd_labels):
            p.add_layout(
                Label(
                    x=-float(rho),
                    y=0.0,
                    text=lbl,
                    text_font_size=font_str,
                    text_color='black',
                    text_align='center',
                    text_baseline='top',
                    y_offset=-6,
                )
            )
    else:
        for rho, lbl in zip(msd_ticks, msd_labels):
            p.add_layout(
                Label(
                    x=0.0,
                    y=float(rho),
                    text=lbl,
                    text_font_size=font_str,
                    text_color='black',
                    text_align='right',
                    text_baseline='middle',
                    x_offset=-6,
                )
            )

    if patternonly:
        solid, dashed = ('URMSD/OSD', 'MSD/OSD') if normalized else ('URMSD', 'MSD')
    elif normalized:
        solid, dashed = 'RMSD/OSD (stick tip), URMSD/OSD (marker)', 'MSD/OSD (marker)'
    else:
        solid, dashed = 'RMSD (stick tip), URMSD (marker)', 'MSD (marker)'
    suffix = '' if normalized else f' [{units}]'
    rmsd_title = f'Solid contours: {solid}{suffix}'
    msd_title = f'Dashed contours: {dashed}{suffix}'

    p.add_layout(
        Label(
            x=0.5 * r_max,
            y=-0.11 * r_max,
            text=rmsd_title,
            text_font_size=font_str,
            text_color='black',
            text_align='center',
            text_baseline='top',
        )
    )
    if left_quadrant:
        p.add_layout(
            Label(
                x=-0.55 * r_max,
                y=-0.11 * r_max,
                text=msd_title,
                text_font_size=font_str,
                text_color='black',
                text_align='center',
                text_baseline='top',
            )
        )
    else:
        p.add_layout(
            Label(
                x=-0.14 * r_max,
                y=0.5 * r_max,
                text=msd_title,
                angle=np.pi / 2.0,
                text_font_size=font_str,
                text_color='black',
                text_align='center',
                text_baseline='bottom',
            )
        )

    cc_vals: tuple[float, ...] = (0.0, *_CC_TICKS)
    if left_quadrant:
        cc_vals += tuple(-c for c in _CC_TICKS) + (-1.0,)
    r_lbl = 1.035 * r_max
    for c in cc_vals:
        theta = float(np.arccos(c))
        deg = float(np.degrees(theta))
        if deg <= 90.0:
            angle = theta
            align = 'left'
        else:
            angle = theta - np.pi
            align = 'right'
        p.add_layout(
            Label(
                x=float(r_lbl * np.cos(theta)),
                y=float(r_lbl * np.sin(theta)),
                text=f'{c:g}',
                angle=angle,
                text_font_size=f'{max(fontsize - 1, 8)}px',
                text_color='black',
                text_align=align,
                text_baseline='middle',
            )
        )

    low, high = (0.4, 0.5) if left_quadrant else (0.6, 0.7)
    t_title = float(np.arccos(0.5 * (low + high)))
    r_title = 1.13 * r_max
    p.add_layout(
        Label(
            x=float(r_title * np.cos(t_title)),
            y=float(r_title * np.sin(t_title)),
            text='CC (marker)',
            text_font_size=font_str,
            text_color='black',
            text_align='left',
            text_baseline='bottom',
        )
    )
