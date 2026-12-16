"""Interactive Bokeh figure and MSD/OSD grayscale bar for the multimetric diagram."""

from collections.abc import Mapping, Sequence
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from bokeh.core.properties import value  # pylint: disable=import-error
from bokeh.layouts import column  # pylint: disable=import-error
from bokeh.models import (  # pylint: disable=import-error
    BoxZoomTool,
    ColumnDataSource,
    FixedTicker,
    HoverTool,
    Label,
    PanTool,
    Range1d,
    ResetTool,
    SaveTool,
    WheelZoomTool,
)
from bokeh.plotting import figure  # pylint: disable=import-error

from .._geometry import (
    DEFAULT_CC_NEG,
    DEFAULT_CC_POS,
    DEFAULT_VD_GRAY_MAX,
    DEFAULT_VD_GRAY_MIN,
    DEFAULT_VD_STEPS,
    R_MAX,
    R_MAX_BY_OUTER_RING,
    THETA_MAX_DEG,
    THETA_MIN_DEG,
    cc_contour_xy,
    check_patternonly_flag,
    check_patternonly_metrics,
    fmt_tick_k,
    gray_hex,
    msd_on_osd_ticks,
    resolve_outer_ring,
    vd_band_polygons,
)

POLAR_PLOT_NAME = 'mmd_polar'

_R_GRID_TICKS_2RING = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4)
_R_LABEL_TICKS_2RING = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
_R_GRID_TICKS_1RING = (0.2, 0.4, 0.6, 0.8)
_R_LABEL_TICKS_1RING = (0.2, 0.4, 0.6, 0.8)
_X_BOUNDS = (-1.72, 1.72)
_Y_BOUNDS = (-1.24, 1.82)

_MMD_OPTIONS: WeakKeyDictionary[Any, dict[str, Any]] = WeakKeyDictionary()


def get_polar_figure(fig: Any) -> Any:
    """Return the inner polar Bokeh figure from either a figure or a Column layout."""
    if hasattr(fig, 'scatter') and hasattr(fig, 'segment'):
        return fig
    for child in getattr(fig, 'children', ()):
        if getattr(child, 'name', None) == POLAR_PLOT_NAME:
            return child
    for child in getattr(fig, 'children', ()):
        if hasattr(child, 'scatter') and hasattr(child, 'segment'):
            return child
    raise TypeError(
        'fig must be a Bokeh figure or layout returned by multimetricdiagram.bokeh.make_figure()'
    )


def get_figure_options(polar: Any) -> dict[str, Any]:
    """Return the stored figure options for a Bokeh multimetric diagram polar figure."""
    return _MMD_OPTIONS.get(polar, {})


def _resolve_fontsize(fontsize: int | None, width: int) -> int:
    if fontsize is None:
        return max(8, round(11 * width / 640))
    if fontsize <= 0:
        raise ValueError(f'fontsize must be > 0, got {fontsize}')
    return int(fontsize)


def _compute_1to1_frame(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    width: int,
    height: int | None,
) -> tuple[int, int, tuple[float, float], tuple[float, float]]:
    """Compute (frame_width, frame_height, x_range, y_range) preserving exact 1:1 aspect ratio."""
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    dx = x_max - x_min
    dy = y_max - y_min
    frame_width = int(width)
    if height is None:
        frame_height = round(frame_width * dy / dx)
    else:
        frame_height = int(height)
        target_ratio = frame_width / frame_height
        data_ratio = dx / dy
        if target_ratio > data_ratio:
            half_x = 0.5 * dy * target_ratio
            cx = 0.5 * (x_min + x_max)
            x_min, x_max = cx - half_x, cx + half_x
        elif target_ratio < data_ratio:
            half_y = 0.5 * dx / target_ratio
            cy = 0.5 * (y_min + y_max)
            y_min, y_max = cy - half_y, cy + half_y
    return frame_width, frame_height, (x_min, x_max), (y_min, y_max)


def _default_tools(tools: str | list[Any] | None, active_scroll: str | None) -> tuple[Any, Any]:
    """Return (tool_list, active_scroll) with aspect-preserving BoxZoomTool by default."""
    if tools is None:
        wheel = WheelZoomTool()
        tool_list: Any = [
            PanTool(),
            wheel,
            BoxZoomTool(match_aspect=True),
            ResetTool(),
            SaveTool(),
        ]
        resolved_scroll: Any = wheel if active_scroll == 'auto' else active_scroll
        return tool_list, resolved_scroll
    return tools, active_scroll


def _create_blank_canvas(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    *,
    width: int,
    height: int | None,
    tools: str | list[Any] | None,
    active_scroll: str | None,
    name: str,
    title: str | None,
) -> tuple[Any, int]:
    """Create a 1:1 white Bokeh figure with axes/grid hidden and return (fig, frame_width)."""
    frame_width, frame_height, (x_min, x_max), (y_min, y_max) = _compute_1to1_frame(
        x_bounds, y_bounds, width, height
    )
    tool_list, resolved_scroll = _default_tools(tools, active_scroll)
    p = figure(
        frame_width=frame_width,
        frame_height=frame_height,
        x_range=Range1d(x_min, x_max),
        y_range=Range1d(y_min, y_max),
        tools=tool_list,
        active_scroll=resolved_scroll,
        toolbar_location='right',
        name=name,
        title=title,
        min_border_left=25,
        min_border_right=25,
    )
    p.axis.visible = False
    p.grid.visible = False
    p.outline_line_color = None
    p.background_fill_color = 'white'
    p.border_fill_color = 'white'
    if title is not None:
        p.title.align = 'center'
    return p, frame_width


def make_figure(
    metrics: Sequence[Mapping[str, Any]],
    *,
    outer_ring: bool | None = None,
    patternonly: bool = False,
    width: int = 640,
    height: int | None = None,
    title: str | None = None,
    show_grayscale_bar: bool = True,
    show_keys: bool = True,
    show_cc_caption: bool = False,
    hover_cc: bool = True,
    fontsize: int | None = None,
    tools: str | list[Any] | None = None,
    active_scroll: str | None = 'auto',
) -> Any:
    """
    Create an interactive 1:1 Bokeh multimetric diagram figure (with optional MSD/OSD bar).

    Args:
        metrics: List or tuple of calculate_metrics() dicts, for the automatic outer_ring
            choice ([] for a blank diagram with the outer ring).
        outer_ring: Whether to draw the outer ring (CC < 0): None (default, automatic: draw
            if metrics is empty or any dict has CC < 0), True (always), or False (inner sector
            only, CC >= 0).
        patternonly: False (default) or True, for metrics from
            calculate_metrics(patternonly=True) (MB = 0, markers without bias sticks): the
            markerstick keys are omitted and the radial label is "URMSD/SDQ" alone. Every
            dict in metrics must have MB = 0, and add_markersticks() raises for MB != 0.
        width: Frame width in pixels (default 640).
        height: Optional frame height in pixels; defaults to exact 1:1 aspect ratio.
        title: Optional figure title.
        show_grayscale_bar: Whether to include the MSD/OSD grayscale bar below the polar plot.
        show_keys: Whether to draw the upper-left and upper-right markerstick keys (ignored
            when patternonly=True).
        show_cc_caption: Whether to draw the CC contour text caption.
        hover_cc: Whether to attach hover tooltips to constant-CC contours.
        fontsize: Font size in pixels; None (default) scales proportionally with width.
        tools: Optional Bokeh tools specification.
        active_scroll: Active scroll tool ('auto' enables WheelZoomTool).

    Returns:
        Bokeh Column(polar_figure, grayscale_bar) if show_grayscale_bar=True, else polar_figure.
    """
    if width <= 0 or (height is not None and height <= 0):
        raise ValueError(f'width and height must be > 0, got ({width}, {height})')
    resolved_font = _resolve_fontsize(fontsize, width)
    has_outer_ring = resolve_outer_ring(outer_ring, metrics)
    check_patternonly_flag(patternonly)
    if patternonly:
        check_patternonly_metrics(metrics)
    r_max = R_MAX_BY_OUTER_RING[has_outer_ring]
    scale = r_max / R_MAX

    x_bounds = (_X_BOUNDS[0] * scale, _X_BOUNDS[1] * scale)
    y_bounds = (_Y_BOUNDS[0] * scale, _Y_BOUNDS[1] * scale)
    p, frame_width = _create_blank_canvas(
        x_bounds,
        y_bounds,
        width=width,
        height=height,
        tools=tools,
        active_scroll=active_scroll,
        name=POLAR_PLOT_NAME,
        title=title,
    )

    _MMD_OPTIONS[p] = {
        'outer_ring': has_outer_ring,
        'patternonly': bool(patternonly),
        'r_max': r_max,
        'fontsize': resolved_font,
        'gray_bar': None,
    }

    _draw_vd_shading(p, outer_ring=has_outer_ring)
    cc_renderers = _draw_cc_contours(p, outer_ring=has_outer_ring)
    unit_renderer = _draw_grid_and_reference_lines(
        p, resolved_font, outer_ring=has_outer_ring, r_max=r_max, scale=scale
    )
    if hover_cc:
        p.add_tools(
            HoverTool(
                renderers=[*cc_renderers, unit_renderer],
                tooltips=[('CC contour', '@cc_label')],
                line_policy='nearest',
            )
        )
    _draw_sector_labels(p, resolved_font, scale=scale, patternonly=bool(patternonly))
    if show_cc_caption:
        _draw_cc_caption(p, resolved_font, outer_ring=has_outer_ring, scale=scale)
    if show_keys and not patternonly:
        _draw_markerstick_keys(p, resolved_font, scale=scale)

    if not show_grayscale_bar:
        return p

    gray_bar = _make_grayscale_bar(frame_width=frame_width, fontsize=resolved_font)
    _MMD_OPTIONS[p]['gray_bar'] = gray_bar
    return column(p, gray_bar)


def _draw_vd_shading(p: Any, *, outer_ring: bool) -> None:
    """Draw the analytic |VD| grayscale shading bands as vector polygons."""
    xs_list, ys_list, colors = vd_band_polygons(
        DEFAULT_VD_STEPS, DEFAULT_VD_GRAY_MIN, DEFAULT_VD_GRAY_MAX, outer_ring=outer_ring
    )
    # matching line_color eliminates canvas subpixel anti-aliasing seams between adjacent bands
    p.patches(
        xs_list,
        ys_list,
        fill_color=colors,
        line_color=colors,
        line_width=0.5,
        level='underlay',
    )


def _contour_cds(levels: list[float], fmt: str) -> ColumnDataSource:
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    labels: list[str] = []
    for level in levels:
        x, y = cc_contour_xy(level)
        xs_list.append(x)
        ys_list.append(y)
        labels.append(format(level, fmt))
    return ColumnDataSource({'xs': xs_list, 'ys': ys_list, 'cc_label': labels})


def _draw_cc_contours(p: Any, *, outer_ring: bool) -> list[Any]:
    """Draw the white constant-CC contour curves (positive, +0.98 dotted, optional negative)."""
    pos_cds = _contour_cds([float(v) for v in DEFAULT_CC_POS], '+.1f')
    r_pos = p.multi_line('xs', 'ys', source=pos_cds, line_color='white', line_width=0.9)

    c098_cds = _contour_cds([0.98], '+.2f')
    r_098 = p.multi_line(
        'xs', 'ys', source=c098_cds, line_color='white', line_width=1.8, line_dash='dotted'
    )
    renderers = [r_pos, r_098]
    if outer_ring:
        neg_cds = _contour_cds([float(v) for v in DEFAULT_CC_NEG], '+.1f')
        r_neg = p.multi_line(
            'xs',
            'ys',
            source=neg_cds,
            line_color='white',
            line_width=0.9,
            line_dash=value([10, 5]),
        )
        renderers.append(r_neg)
    return renderers


def _draw_grid_and_reference_lines(
    p: Any, fontsize: int, *, outer_ring: bool, r_max: float, scale: float
) -> Any:
    """Draw circular gridlines, radial labels, reference lines, unit circle and origin star."""
    theta = np.deg2rad(np.linspace(THETA_MIN_DEG, THETA_MAX_DEG, 360))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    grid_ticks = _R_GRID_TICKS_2RING if outer_ring else _R_GRID_TICKS_1RING
    label_ticks = _R_LABEL_TICKS_2RING if outer_ring else _R_LABEL_TICKS_1RING

    for r_grid in grid_ticks:
        if np.isclose(r_grid, 1.0):
            continue
        p.line(r_grid * cos_t, r_grid * sin_t, line_color='black', line_width=0.6)

    # outer sector frame: r = r_max arc and the two radial edges at -45° and 225°
    if outer_ring:
        p.line(r_max * cos_t, r_max * sin_t, line_color='black', line_width=0.9)
    for edge_deg in (THETA_MIN_DEG, THETA_MAX_DEG):
        rad = np.deg2rad(edge_deg)
        p.line(
            [0.0, r_max * np.cos(rad)],
            [0.0, r_max * np.sin(rad)],
            line_color='black',
            line_width=0.9,
        )

    # radial tick labels just outside the -45° radial edge (matching matplotlib's rlabel_position)
    font_str = f'{fontsize}px'
    edge_rad = np.deg2rad(THETA_MIN_DEG)
    ex, ey = float(np.cos(edge_rad)), float(np.sin(edge_rad))
    nx, ny = float(np.sin(edge_rad)), float(-np.cos(edge_rad))
    for r_val in label_ticks:
        p.add_layout(
            Label(
                x=r_val * ex + 0.055 * scale * nx,
                y=r_val * ey + 0.055 * scale * ny,
                text=f'{r_val:.1f}',
                text_font_size=font_str,
                text_color='black',
                text_align='center',
                text_baseline='top',
            )
        )

    # unit circle (CC = 0): white inside 2-ring diagram, black outer boundary in 1-ring diagram
    unit_cds = _contour_cds([0.0], '.1f')
    unit_color = 'white' if outer_ring else 'black'
    unit_lw = 1.6 if outer_ring else 1.2
    unit_renderer = p.multi_line(
        'xs', 'ys', source=unit_cds, line_color=unit_color, line_width=unit_lw
    )

    # dashed radials at 22.5° and 157.5° (equal VS and CC contributions to URMSD/SDQ)
    for angle_deg in (22.5, 157.5):
        rad = np.deg2rad(angle_deg)
        p.line(
            [0.0, r_max * np.cos(rad)],
            [0.0, r_max * np.sin(rad)],
            line_color='black',
            line_dash='dashed',
            line_width=0.9,
        )

    # vertical MSD = OSD line (90°) and continuation below origin (270°)
    p.line([0.0, 0.0], [-0.56 * scale, r_max], line_color='black', line_width=1.2)

    # origin star (perfect agreement)
    p.scatter([0.0], [0.0], marker='star', size=14, fill_color='black', line_color='black')
    return unit_renderer


def _draw_sector_labels(p: Any, fontsize: int, *, scale: float, patternonly: bool = False) -> None:
    """Draw MSD < OSD, MSD > OSD and radial axis labels in the open bottom wedge."""
    font_str = f'{fontsize}px'
    r_msd = 0.44 * scale
    delta = 5.0
    for angle_deg, text, align in (
        (270.0 - delta, 'MSD\n<\nOSD', 'right'),
        (270.0 + delta, 'MSD\n>\nOSD', 'left'),
    ):
        rad = np.deg2rad(angle_deg)
        p.add_layout(
            Label(
                x=float(r_msd * np.cos(rad)),
                y=float(r_msd * np.sin(rad)),
                text=text,
                text_font_size=font_str,
                text_color='black',
                text_align=align,
                text_baseline='middle',
            )
        )

    rad_rmsd = np.deg2rad(-65.0)
    p.add_layout(
        Label(
            x=float(1.16 * scale * np.cos(rad_rmsd)),
            y=float(1.16 * scale * np.sin(rad_rmsd)),
            text='\nURMSD/SDQ' if patternonly else 'RMSD/SDQ,\nURMSD/SDQ',
            text_font_size=font_str,
            text_color='black',
            text_align='center',
            text_baseline='middle',
        )
    )


def _draw_cc_caption(p: Any, fontsize: int, *, outer_ring: bool, scale: float) -> None:
    """Draw the CC white-contour legend caption in the lower-left white space."""
    if outer_ring:
        lines = (
            ('CC: white contours', 0.0),
            ('Inner to outer:', 0.06),
            ('dotted +0.98', 0.12),
            ('solid +0.9 to +0.1', 0.12),
            ('solid thick 0.0', 0.12),
            ('dashed -0.1 to -0.9', 0.12),
        )
    else:
        lines = (
            ('CC: white contours', 0.0),
            ('Inner to outer:', 0.06),
            ('dotted +0.98', 0.12),
            ('solid +0.9 to +0.1', 0.12),
            ('outer boundary 0.0', 0.12),
        )
    font_str = f'{max(fontsize - 1, 8)}px'
    x0 = -1.68 * scale
    y0 = -0.82 * scale
    dy = 0.08 * scale
    for i, (text, indent) in enumerate(lines):
        p.add_layout(
            Label(
                x=x0 + indent * scale,
                y=y0 - i * dy,
                text=text,
                text_font_size=font_str,
                text_color='black',
                text_align='left',
                text_baseline='middle',
            )
        )


def _draw_markerstick_keys(p: Any, fontsize: int, *, scale: float) -> None:
    """Draw the two markerstick keys (MB/SDQ > 0 upper right, < 0 upper left)."""
    r = 1.60 * scale
    font_str = f'{max(fontsize - 1, 8)}px'
    for theta_deg, stick_len_base, sign_lbl in ((60.0, 0.52, '>0'), (120.0, -0.52, '<0')):
        stick_len = stick_len_base * scale
        theta = np.deg2rad(theta_deg)
        rot_rad = np.deg2rad(theta_deg - 90.0)
        x0 = float(r * np.cos(theta))
        y0 = float(r * np.sin(theta))
        tx = float(np.sin(theta))
        ty = float(-np.cos(theta))
        ux = float(np.cos(theta))
        uy = float(np.sin(theta))
        x1 = x0 + stick_len * tx
        y1 = y0 + stick_len * ty

        p.line([x0, x1], [y0, y1], line_color='black', line_width=1.5)
        for marker, size in (('circle', 11), ('square', 9), ('triangle', 8)):
            p.scatter(
                [x0],
                [y0],
                marker=marker,
                size=size,
                angle=rot_rad,
                fill_color=None,
                line_color='black',
                line_width=1.2,
            )

        mid_x, mid_y = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        for x, y, text, align, baseline in (
            (mid_x + 0.07 * scale * ux, mid_y + 0.07 * scale * uy, 'MB/SDQ', 'center', 'bottom'),
            (mid_x - 0.07 * scale * ux, mid_y - 0.07 * scale * uy, sign_lbl, 'center', 'top'),
            (x1 - 0.07 * scale * ux, y1 - 0.07 * scale * uy, 'RMSD/SDQ', 'center', 'top'),
            (x0 + 0.11 * scale * ux, y0 + 0.11 * scale * uy, 'MSD/OSD', 'center', 'bottom'),
            (x0 - 0.09 * scale * ux, y0 - 0.09 * scale * uy, 'URMSD/SDQ', 'center', 'top'),
        ):
            p.add_layout(
                Label(
                    x=x,
                    y=y,
                    text=text,
                    angle=rot_rad,
                    text_font_size=font_str,
                    text_color='black',
                    text_align=align,
                    text_baseline=baseline,
                )
            )
        cc_dir = -1.0 if stick_len > 0 else 1.0
        p.add_layout(
            Label(
                x=x0 + cc_dir * 0.12 * scale * tx,
                y=y0 + cc_dir * 0.12 * scale * ty,
                text='CC',
                angle=rot_rad,
                text_font_size=font_str,
                text_color='black',
                text_align='right' if stick_len > 0 else 'left',
                text_baseline='middle',
            )
        )


def _make_grayscale_bar(*, frame_width: int, fontsize: int) -> Any:
    """Create the mirrored MSD/OSD grayscale bar key as a compact Bokeh figure."""
    vd_steps = DEFAULT_VD_STEPS
    n_bins = len(vd_steps) - 1
    gray_steps = np.linspace(DEFAULT_VD_GRAY_MAX, DEFAULT_VD_GRAY_MIN, n_bins)
    x_right = 0.5 + 0.5 * np.linspace(0.0, 1.0, n_bins + 1)
    x_left = 0.5 - 0.5 * np.linspace(0.0, 1.0, n_bins + 1)[::-1]

    lefts: list[float] = []
    rights: list[float] = []
    colors: list[str] = []
    for j in range(n_bins):
        lefts.append(float(x_right[j]))
        rights.append(float(x_right[j + 1]))
        colors.append(gray_hex(float(gray_steps[j])))
        lefts.append(float(x_left[j]))
        rights.append(float(x_left[j + 1]))
        colors.append(gray_hex(float(gray_steps[n_bins - 1 - j])))

    tick_x, tick_k = msd_on_osd_ticks(vd_steps)

    # match polar figure's exact frame_width and left/right borders so column() centers both at 0px
    gray_bar = figure(
        frame_width=frame_width,
        frame_height=24,
        x_range=Range1d(0.0, 1.0),
        y_range=Range1d(0.0, 1.0),
        tools='',
        toolbar_location=None,
        title='MSD/OSD',
        min_border_left=25,
        min_border_right=25,
        min_border_top=4,
        min_border_bottom=10,
    )
    gray_bar.title.align = 'center'
    gray_bar.title.text_font_size = f'{fontsize}px'
    gray_bar.title.text_font_style = 'normal'
    gray_bar.grid.visible = False
    gray_bar.yaxis.visible = False
    gray_bar.outline_line_color = 'black'
    gray_bar.background_fill_color = 'white'
    gray_bar.border_fill_color = 'white'

    gray_bar.quad(
        left=lefts,
        right=rights,
        bottom=0.0,
        top=1.0,
        fill_color=colors,
        line_color=None,
    )
    gray_bar.line([0.5, 0.5], [0.0, 1.0], line_color='black', line_width=1.2)

    gray_bar.xaxis.ticker = FixedTicker(ticks=[float(x) for x in tick_x])
    gray_bar.xaxis.major_label_overrides = {
        float(x): fmt_tick_k(float(k)) for x, k in zip(tick_x, tick_k)
    }
    gray_bar.xaxis.major_label_orientation = np.pi / 4
    gray_bar.xaxis.major_label_text_font_size = f'{max(fontsize - 1, 8)}px'
    gray_bar.xaxis.minor_tick_line_color = None
    return gray_bar
