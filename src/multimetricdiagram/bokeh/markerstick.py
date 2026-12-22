"""Markersticks, shared colormaps, hover tooltips and HTML export for Bokeh."""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from bokeh import palettes as bokeh_palettes  # pylint: disable=import-error
from bokeh.core.enums import MarkerType  # pylint: disable=import-error
from bokeh.core.properties import value  # pylint: disable=import-error
from bokeh.embed import file_html  # pylint: disable=import-error
from bokeh.models import (  # pylint: disable=import-error
    ColorBar,
    ColumnDataSource,
    HoverTool,
    Legend,
    LegendItem,
    LinearColorMapper,
    Title,
)
from bokeh.resources import CDN, INLINE  # pylint: disable=import-error
from matplotlib.colors import Colormap, to_hex

from .._colormaps import resolve_cmap
from .._defaults import ALPHA, MARKER_SIZE, STICK_LINEWIDTH
from .._geometry import (
    DEFAULT_VD_STEPS,
    extract_color_values,
    markerstick_geometry,
    normalize_metrics_input,
    resolve_color_limits,
)
from ..markerstick import _warn_if_zero_bias
from .figure import get_figure_options, get_polar_figure

_MPL_MARKER_MAP: dict[str, str] = {
    'o': 'circle',
    's': 'square',
    '^': 'triangle',
    'v': 'inverted_triangle',
    'd': 'diamond',
    'D': 'diamond',
    '*': 'star',
    '+': 'plus',
    'x': 'x',
    'h': 'hex',
    'H': 'hex',
}

_MPL_DASH_MAP: dict[str, str] = {
    '-': 'solid',
    '--': 'dashed',
    ':': 'dotted',
    '-.': 'dotdash',
}

_METRIC_CDS_KEYS = (
    'DIAS',
    'RMSDonSDQ',
    'URMSDonSDQ',
    'MBonSDQ',
    'CC',
    'VS',
    'VD',
    'MSDonOSD',
    'RMSD',
    'URMSD',
    'MB',
    'MSD',
    'OSD',
    'SDQ',
    'n',
)

_DEFAULT_HOVER_METRICS = (
    ('DIAS', '@DIAS{0.000}'),
    ('RMSD/SDQ', '@RMSDonSDQ{0.000}'),
    ('URMSD/SDQ', '@URMSDonSDQ{0.000}'),
    ('MB/SDQ', '@MBonSDQ{+0.000}'),
    ('CC', '@CC{0.000}'),
    ('VS', '@VS{0.000}'),
    ('MSD/OSD', '@MSDonOSD{0.000}'),
    ('n', '@n'),
)

_NEUTRAL_LEGEND_COLOR = '#333333'
_MISSING_COLOR = 'black'
_DEFAULT_COLOR_STEPS = 2 * (len(DEFAULT_VD_STEPS) - 1)


@dataclass
class BokehColorMap:
    """Shared color mapper and label for coloring markersticks across one or more groups."""

    mapper: Any
    label: str | None = None
    palette: str | Sequence[str] = 'brightovergray'


class BokehMarkerSticks(NamedTuple):
    """Bokeh objects created by add_markersticks() / add_markerstick()."""

    source: Any
    markers: Any
    sticks: Any
    colormap: BokehColorMap | None


def _n_bokeh_steps(color_steps: int | bool | None) -> int | None:
    if color_steps is None or (isinstance(color_steps, (bool, np.bool_)) and not color_steps):
        return None
    if isinstance(color_steps, (bool, np.bool_)):
        return _DEFAULT_COLOR_STEPS
    if not isinstance(color_steps, (int, np.integer)) or color_steps < 1:
        raise ValueError(f'color_steps must be None, True or an int >= 1, got {color_steps!r}')
    return int(color_steps)


def _sample_hex_sequence(colors: Sequence[str], n_steps: int) -> list[str]:
    seq = list(colors)
    if n_steps == 1:
        return [seq[len(seq) // 2]]
    idx = np.round(np.linspace(0, len(seq) - 1, n_steps)).astype(int)
    return [seq[int(i)] for i in idx]


def _resolve_palette(
    palette: str | Colormap | Sequence[str],
    *,
    n_steps: int | None = None,
) -> str | list[str]:
    """Resolve built-in, Bokeh, optional colorcet, matplotlib, or hex-sequence palettes."""
    n_samples = 256 if n_steps is None else n_steps
    if isinstance(palette, Colormap):
        return [to_hex(palette(v)) for v in np.linspace(0.0, 1.0, n_samples)]
    if not isinstance(palette, str):
        seq = list(palette)
        return seq if n_steps is None else _sample_hex_sequence(seq, n_steps)
    if palette in bokeh_palettes.__palettes__:
        if n_steps is None:
            return palette
        return _sample_hex_sequence(getattr(bokeh_palettes, palette), n_steps)
    try:
        cmap = resolve_cmap(palette)
    except KeyError as exc:
        raise ValueError(
            f'Unknown palette {palette!r}: expected "brightovergray", '
            '"brightovergray_colorblindfriendlier", a Bokeh palette name, matplotlib colormap '
            'name, optional colorcet name, Colormap instance, or sequence of hex colors'
        ) from exc
    return [to_hex(cmap(v)) for v in np.linspace(0.0, 1.0, n_samples)]


def make_colormap(
    vmin: float,
    vmax: float,
    *,
    palette: str | Colormap | Sequence[str] = 'brightovergray',
    color_steps: int | bool | None = None,
    label: str | None = None,
) -> BokehColorMap:
    """Create a shared LinearColorMapper wrapper for coloring markersticks by a variable."""
    low = float(vmin)
    high = float(vmax)
    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError(f'vmin and vmax must be finite, got ({vmin!r}, {vmax!r})')
    if low > high:
        raise ValueError(f'vmin must be <= vmax, got ({vmin!r}, {vmax!r})')
    if low == high:
        pad = 0.1 if low == 0.0 else abs(low) * 0.1
        low -= pad
        high += pad
    n_steps = _n_bokeh_steps(color_steps)
    resolved_palette = _resolve_palette(palette, n_steps=n_steps)
    mapper = LinearColorMapper(
        palette=resolved_palette, low=low, high=high, nan_color=_MISSING_COLOR
    )
    return BokehColorMap(mapper=mapper, label=label, palette=resolved_palette)


def _normalize_bokeh_metrics(
    metrics: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    labels: Sequence[Any] | None,
) -> tuple[list[Mapping[str, Any]], list[str]]:
    items, dict_keys = normalize_metrics_input(metrics)
    if labels is not None:
        return items, _coerce_labels(labels, len(items))
    if dict_keys is not None:
        return items, dict_keys
    return items, [''] * len(items)


def _coerce_labels(labels: Sequence[Any], expected_len: int) -> list[str]:
    if isinstance(labels, (str, bytes)) or not isinstance(labels, (Sequence, np.ndarray)):
        raise TypeError(f'labels must be a sequence, got {type(labels).__name__}')
    if len(labels) != expected_len:
        raise ValueError(
            f'labels length ({len(labels)}) must match metrics length ({expected_len})'
        )
    return ['' if lbl is None else str(lbl) for lbl in labels]


def _render_markersticks(
    polar: Any,
    metrics_list: list[Mapping[str, Any]],
    geoms: list[Any],
    *,
    resolved_labels: list[str],
    cds_keys: tuple[str, ...],
    metric_tooltips: Sequence[tuple[str, str]],
    group: str | None,
    markerstick_style: Mapping[str, Any] | None,
    color_by: str | Sequence[float] | None,
    color_label: str | None,
    palette: str | Colormap | Sequence[str],
    color_steps: int | bool | None,
    vmin: float | None,
    vmax: float | None,
    colormap: BokehColorMap | None,
    hover_data: Mapping[str, Sequence[Any]] | None,
    hide_sticks: bool = False,
) -> BokehMarkerSticks:
    """Shared Bokeh renderer for multimetric and Taylor diagram markersticks."""
    n_items = len(metrics_list)
    cds_data: dict[str, list[Any]] = {
        'x0': [g.x0 for g in geoms],
        'y0': [g.y0 for g in geoms],
        'x1': [g.x1 for g in geoms],
        'y1': [g.y1 for g in geoms],
        'angle': [float(np.deg2rad(g.rotation_deg)) for g in geoms],
        'label': resolved_labels,
        'group': [group or ''] * n_items,
    }
    for key in cds_keys:
        cds_data[key] = [m.get(key, np.nan) for m in metrics_list]

    extra_tooltips: list[tuple[str, str]] = []
    if hover_data is not None:
        if not isinstance(hover_data, Mapping):
            raise TypeError(f'hover_data must be a mapping, got {type(hover_data).__name__}')
        for col_name, values in hover_data.items():
            val_list = list(values)
            if len(val_list) != n_items:
                raise ValueError(
                    f'hover_data[{col_name!r}] length ({len(val_list)}) '
                    f'must match metrics length ({n_items})'
                )
            safe_col = f'_extra_{len(extra_tooltips)}'
            cds_data[safe_col] = val_list
            extra_tooltips.append((str(col_name), f'@{{{safe_col}}}'))

    resolved_style = _resolve_bokeh_style(markerstick_style)
    active_cmap: BokehColorMap | None = None
    color_spec: Any = resolved_style['color']

    if color_by is not None:
        color_vals, inferred_label = extract_color_values(color_by, metrics_list)
        bad_mask = ~np.isfinite(color_vals)
        if np.any(bad_mask):
            warnings.warn(
                f'{int(bad_mask.sum())} non-finite value(s) in color_by; '
                f'drawing in {_MISSING_COLOR!r}',
                UserWarning,
                stacklevel=3,
            )
        # replace inf with NaN so Bokeh's LinearColorMapper uses nan_color='black'
        sanitized = np.where(bad_mask, np.nan, color_vals)
        cds_data['_color_value'] = sanitized.tolist()
        title = color_label if color_label is not None else inferred_label
        if colormap is not None:
            active_cmap = colormap
        else:
            lo, hi = resolve_color_limits(color_vals, vmin=vmin, vmax=vmax)
            active_cmap = make_colormap(
                lo, hi, palette=palette, color_steps=color_steps, label=title
            )
        _attach_colorbar(polar, active_cmap, alpha=resolved_style['alpha'])
        color_spec = {'field': '_color_value', 'transform': active_cmap.mapper}
        shown = {field.partition('{')[0] for _, field in metric_tooltips}
        if not (isinstance(color_by, str) and f'@{color_by}' in shown):
            tip_label = active_cmap.label or 'Value'
            extra_tooltips.insert(0, (tip_label, '@_color_value{0.000}'))

    source = ColumnDataSource(cds_data)
    fill_color: Any = color_spec if resolved_style['filled'] else resolved_style['fill_color']

    sticks = polar.segment(
        'x0',
        'y0',
        'x1',
        'y1',
        source=source,
        line_color=color_spec,
        line_width=0.0 if hide_sticks else resolved_style['line_width'],
        line_dash=resolved_style['line_dash'],
        line_alpha=0.0 if hide_sticks else resolved_style['alpha'],
        visible=not hide_sticks,
    )
    markers = polar.scatter(
        'x0',
        'y0',
        source=source,
        marker=resolved_style['marker'],
        size=resolved_style['size'],
        angle='angle',
        fill_color=fill_color,
        fill_alpha=resolved_style['alpha'],
        line_color=color_spec,
        line_width=resolved_style['marker_line_width'],
        line_alpha=resolved_style['alpha'],
    )

    if group is not None:
        _add_legend_entry(
            polar,
            group=group,
            markers=markers,
            sticks=sticks,
            style=resolved_style,
            colormapped=active_cmap is not None,
            hide_sticks=hide_sticks,
        )

    tooltips: list[tuple[str, str]] = []
    if any(lbl != '' for lbl in resolved_labels):
        tooltips.append(('Label', '@label'))
    if group is not None:
        tooltips.append(('Group', '@group'))
    tooltips.extend(metric_tooltips)
    tooltips.extend(extra_tooltips)
    polar.add_tools(HoverTool(renderers=[markers], tooltips=tooltips))

    return BokehMarkerSticks(source=source, markers=markers, sticks=sticks, colormap=active_cmap)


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
    """
    Add a group of markersticks as one ColumnDataSource with hover tooltips and legend.

    Args:
        fig: Bokeh figure or Column layout returned by make_figure().
        metrics: Sequence of calculate_metrics() dicts, or a {label: metrics_dict} mapping.
            When a mapping is passed and labels is None, its keys are used as hover labels.
        labels: Optional sequence of hover labels (one per markerstick).
        group: Optional group name shown in hover tooltips and interactive legend.
        markerstick_style: Optional style dict (e.g. {'marker': 's', 'color': 'b',
            'filled': True, 'alpha': 0.8}).
        color_by: Optional metrics dict key or numeric sequence to color markersticks by.
            Non-finite values emit a UserWarning and are drawn in 'black'.
        color_label: Optional colorbar title; defaults to color_by if it is a metric key string.
        palette: 'brightovergray' (default), 'brightovergray_colorblindfriendlier' (both also
            accept a '_r' suffix), any Bokeh palette name, matplotlib colormap name, optional
            colorcet name (e.g. 'fire', 'bmy', 'cet_rainbow'), Colormap instance, or sequence
            of hex colors.
        color_steps: None (default) for continuous colors; True for 20 equal steps (matching
            the MSD/OSD grayscale bar); or the number of discrete steps (e.g. 5 to 7 works
            well with 'brightovergray_colorblindfriendlier').
        vmin: Optional lower bound of color range.
        vmax: Optional upper bound of color range.
        colormap: Optional BokehColorMap from make_colormap() to share across multiple groups;
            color_label, palette, color_steps, vmin and vmax are then ignored.
        hover_data: Optional {column_label: sequence} mapping of extra hover tooltip fields.

    Returns:
        BokehMarkerSticks(source, markers, sticks, colormap).
    """
    polar = get_polar_figure(fig)
    opts = get_figure_options(polar)
    patternonly = opts.get('patternonly')
    metrics_list, resolved_labels = _normalize_bokeh_metrics(metrics, labels)
    geoms = [
        markerstick_geometry(
            m,
            outer_ring=opts.get('outer_ring'),
            patternonly=bool(patternonly),
            make_fn_name='make_figure',
        )
        for m in metrics_list
    ]
    for m in metrics_list:
        _warn_if_zero_bias(patternonly, m['MBonSDQ'], stacklevel=2, make_fn_name='make_figure')
    tooltips = (
        tuple(item for item in _DEFAULT_HOVER_METRICS if item[0] not in ('RMSD/SDQ', 'MB/SDQ'))
        if patternonly
        else _DEFAULT_HOVER_METRICS
    )
    return _render_markersticks(
        polar,
        metrics_list,
        geoms,
        resolved_labels=resolved_labels,
        cds_keys=_METRIC_CDS_KEYS,
        metric_tooltips=tooltips,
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
        hide_sticks=bool(patternonly),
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
    """Add a single markerstick to a Bokeh multimetric diagram."""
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


def save(
    fig: Any,
    path: str | Path,
    *,
    title: str = 'Multimetric Diagram',
    inline: bool = False,
) -> Path:
    """Save a Bokeh multimetric diagram (or Taylor diagram) figure as standalone HTML."""
    out = Path(path)
    resources = INLINE if inline else CDN
    html = file_html(fig, resources=resources, title=title)
    out.write_text(html, encoding='utf-8')
    return out


def _resolve_bokeh_style(markerstick_style: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = dict(markerstick_style) if markerstick_style is not None else {}
    marker_sub = raw.pop('marker', {}) if isinstance(raw.get('marker'), Mapping) else {}
    stick_sub = raw.pop('stick', {}) if isinstance(raw.get('stick'), Mapping) else {}

    flat_keys = {'marker', 'color', 'alpha', 'filled', 'size', 'markersize'}
    flat_keys |= {'fill_color', 'facecolors', 'facecolor', 'marker_line_width', 'linewidths'}
    flat_keys |= {'line_width', 'linewidth', 'lw', 'line_dash', 'linestyle'}
    marker_keys = {'marker', 'facecolors', 'facecolor', 'linewidths'}
    stick_keys = {'line_dash', 'linestyle', 'linewidth', 'lw'}
    unsupported = sorted(
        (set(raw) - flat_keys) | (set(marker_sub) - marker_keys) | (set(stick_sub) - stick_keys)
    )
    if unsupported:
        raise ValueError(f'markerstick_style keys not supported by Bokeh backend: {unsupported}')

    marker_raw = str(marker_sub.get('marker', raw.get('marker', 'circle')))
    marker = _MPL_MARKER_MAP.get(marker_raw, marker_raw)
    if marker not in MarkerType:
        raise ValueError(f'marker {marker_raw!r} is not supported by the Bokeh backend')

    color = to_hex(raw.get('color', 'red'), keep_alpha=True)

    dash_raw = stick_sub.get(
        'line_dash',
        stick_sub.get('linestyle', raw.get('line_dash', raw.get('linestyle', 'solid'))),
    )
    if isinstance(dash_raw, str):
        line_dash: Any = _MPL_DASH_MAP.get(dash_raw, dash_raw)
    else:
        line_dash = value(list(dash_raw))

    fill_raw = marker_sub.get(
        'facecolors',
        marker_sub.get(
            'facecolor',
            raw.get('fill_color', raw.get('facecolors', raw.get('facecolor', None))),
        ),
    )
    fill_color = (
        None
        if fill_raw is None or (isinstance(fill_raw, str) and fill_raw.lower() == 'none')
        else to_hex(fill_raw, keep_alpha=True)
    )

    return {
        'marker': marker,
        'color': color,
        'size': float(raw.get('size', raw.get('markersize', MARKER_SIZE - 2))),
        'alpha': float(raw.get('alpha', ALPHA)),
        'line_width': float(
            stick_sub.get(
                'linewidth',
                stick_sub.get(
                    'lw',
                    raw.get('line_width', raw.get('linewidth', raw.get('lw', STICK_LINEWIDTH))),
                ),
            )
        ),
        'marker_line_width': float(
            marker_sub.get('linewidths', raw.get('marker_line_width', raw.get('linewidths', 1.5)))
        ),
        'line_dash': line_dash,
        'fill_color': fill_color,
        'filled': bool(raw.get('filled', False)) and fill_raw is None,
    }


def _attach_colorbar(polar: Any, cmap: BokehColorMap, *, alpha: float = ALPHA) -> None:
    """Attach one horizontal ColorBar below the grayscale bar (or plot) per unique mapper."""
    opts = get_figure_options(polar)
    target = opts.get('gray_bar') or polar
    fontsize = int(opts.get('fontsize', 11))
    for item in target.below:
        if isinstance(item, ColorBar) and item.color_mapper is cmap.mapper:
            return
    if cmap.label:
        target.add_layout(
            Title(
                text=cmap.label,
                align='center',
                text_font_size=f'{fontsize}px',
                text_font_style='normal',
                standoff=8,
            ),
            'below',
        )
    cb = ColorBar(
        color_mapper=cmap.mapper,
        orientation='horizontal',
        title='',
        major_label_text_font_size=f'{max(fontsize - 1, 8)}px',
        major_tick_line_color='black',
        major_tick_in=0,
        major_tick_out=4,
        height=20,
        bar_line_color='black',
        bar_line_width=1,
        scale_alpha=alpha,
        padding=0,
        margin=0,
    )
    target.add_layout(cb, 'below')


def _add_legend_entry(
    polar: Any,
    *,
    group: str,
    markers: Any,
    sticks: Any,
    style: Mapping[str, Any],
    colormapped: bool,
    hide_sticks: bool = False,
) -> None:
    """Add an interactive click-to-hide legend entry above the polar plot."""
    legend = next((item for item in polar.above if isinstance(item, Legend)), None)
    if legend is None:
        legend = Legend(
            items=[],
            orientation='horizontal',
            location='center',
            click_policy='hide',
            border_line_color=None,
            background_fill_alpha=0.0,
        )
        polar.add_layout(legend, 'above')

    if colormapped:
        # neutral dark proxy keeps shape=group separate from colorbar=value while toggling both;
        # a single NaN point makes Bokeh render the legend icon without drawing anything on canvas
        proxy = polar.scatter(
            [np.nan],
            [np.nan],
            marker=style['marker'],
            size=style['size'],
            fill_color=_NEUTRAL_LEGEND_COLOR if style['filled'] else None,
            line_color=_NEUTRAL_LEGEND_COLOR,
            line_width=style['marker_line_width'],
        )
        proxy.js_link('visible', markers, 'visible')
        proxy.js_link('visible', sticks, 'visible')
        if hide_sticks:
            legend.items.append(LegendItem(label=group, renderers=[proxy]))
        else:
            proxy_stick = polar.segment(
                [np.nan],
                [np.nan],
                [np.nan],
                [np.nan],
                line_color=_NEUTRAL_LEGEND_COLOR,
                line_width=style['line_width'],
                line_dash=style['line_dash'],
            )
            proxy.js_link('visible', proxy_stick, 'visible')
            legend.items.append(LegendItem(label=group, renderers=[proxy, proxy_stick]))
    else:
        renderers = [markers] if hide_sticks else [markers, sticks]
        legend.items.append(LegendItem(label=group, renderers=renderers))
