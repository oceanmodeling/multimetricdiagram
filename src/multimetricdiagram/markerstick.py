"""Markersticks on the multimetric diagram: add_markerstick(), add_markersticks()."""

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PathCollection
from matplotlib.colorbar import Colorbar
from matplotlib.colors import (
    BoundaryNorm,
    Colormap,
    ListedColormap,
    Normalize,
    is_color_like,
    to_rgba,
)
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

from ._colormaps import resolve_cmap
from ._defaults import (
    ALPHA,
    LABEL_FONTSIZE,
    LABEL_POSITION_PRESETS,
    MARKER_FACECOLOR,
    MARKER_SHAPE,
    MARKER_SIZE,
    MARKERSTICK_COLOR,
    STICK_LINEWIDTH,
)
from ._geometry import (
    extract_color_values,
    markerstick_geometry,
    normalize_metrics_input,
    resolve_color_limits,
)
from ._text import text_polar

# set by make_fig_axes() on ax_polar: whether it drew the outer ring (CC < 0), True or False
_OUTER_RING_ATTR = '_mmd_outer_ring'
# set by make_fig_axes() on ax_polar: whether the diagram is pattern-only, True or False
_PATTERNONLY_ATTR = '_mmd_patternonly'
_GRAYSCALE_BAR_AX_ATTR = '_mmd_grayscale_bar_ax'
_FONTSIZE_ATTR = '_mmd_fontsize'
_COLORBAR_ATTR = '_mmd_colorbar_info'
_MISSING_COLOR = 'black'


def _warn_if_zero_bias(
    patternonly: bool | None,
    mb: float,
    stacklevel: int,
    *,
    make_fn_name: str = 'make_fig_axes',
) -> None:
    """UserWarning for MB = 0 on a diagram that is not pattern-only (patternonly False); none
    if patternonly is None (axes not from make_fig_axes()). stacklevel counts from here."""
    if patternonly is False and mb == 0:
        warnings.warn(
            "metrics has MB = 0 (as from calculate_metrics(patternonly=True)), so there is no "
            f"stick; for a pattern-only diagram use {make_fn_name}(patternonly=True)",
            UserWarning,
            stacklevel=stacklevel + 1,
        )


class MarkerStick(NamedTuple):
    """The artists add_markerstick() draws: the marker, the stick and the labels."""

    marker: PathCollection
    stick: Line2D
    labels: list[PathPatch]


class MarkerSticks(NamedTuple):
    """The result of add_markersticks(): markersticks, ScalarMappable and optional Colorbar."""

    markersticks: list[MarkerStick]
    mappable: ScalarMappable | None
    colorbar: Colorbar | None


def add_markerstick(
    ax: Any,
    metrics: dict[str, float],
    *,
    markerstick_style: dict[str, Any] | None = None,
    label_info: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> MarkerStick:
    """
    Add a markerstick (marker, stick, optional text labels) for one metrics dict to polar axes.

    On the CC = 0 circle (|1 - (URMSD/SDQ)²| < 1e-12), theta = -45 + 135*VS deg (or mirrored).

    Args:
        ax: Polar axes (e.g. from make_fig_axes()).
        metrics: Dict returned by calculate_metrics(); CC must be >= 0 if make_fig_axes() drew
            the diagram without the outer ring (see its metrics and outer_ring arguments).
        markerstick_style: Optional dict styling marker, stick and label color; keys are routed
            by _resolve_markerstick_style(). Defaults: color 'r'; open (unfilled) 'o' marker,
            size 14; stick linewidth 1.5; alpha 0.6 (marker and stick); zorder 2. Pass
            'filled': True to fill the marker face with the markerstick color (unless an
            explicit facecolors/facecolor is also given). A flat 'zorder' sets marker and stick;
            'zorder' in the 'marker' or 'stick' sub-dict sets that part alone.
        label_info: None (default, no labels), a label dict, or a list of label dicts. Each
            dict needs 'text' (any object, converted with str(); None gives ''); labels are
            rotated parallel to the stick. Optional keys:

            - 'position' preset (offsets in multiples of fontsize; unlisted offsets are 0):
                - 'outside' (default; away from origin): va='bottom', ha='center', out_offset=0.1
                - 'inside' (toward origin): va='top', ha='center', out_offset=-0.1
                - 'beside' (opposite the stick): va='center'; if MB/SDQ >= 0, ha='right',
                  cw_offset=-0.1, else ha='left', cw_offset=0.1
            - 'va', 'ha', 'out_offset' (+ outward), 'cw_offset' (+ clockwise): override the
              preset. A nonzero offset is a gap from the marker's edge as drawn (shape, size and
              half the edge linewidth) to the label's va/ha point; 0 keeps that point at the
              marker center.
            - 'fontsize': default 10.
            - 'color': default the marker's edge color; if that is 'none' or fully transparent
              as drawn (after the marker alpha), the marker's face color if visible, else 'k'.
            - 'alpha', 'zorder': default the marker's.
            - Other keys are passed to text_polar() (e.g. 'fontweight').

    Returns:
        MarkerStick(marker, stick, labels): the PathCollection from ax.scatter(), the Line2D
        from ax.plot(), and a list of PathPatch labels (one per label dict). It unpacks like the
        earlier 3-tuple: marker, stick, labels = add_markerstick(...).

    Raises:
        ValueError: metrics is incomplete or inconsistent; CC < 0 on a diagram without the outer
            ring (pass all the metrics to make_fig_axes(), or use its outer_ring=True); the
            diagram is pattern-only (make_fig_axes(patternonly=True)) but MB is not 0; or a
            label dict is invalid.
        TypeError: label_info, or an item in it, has the wrong type.

    Warns:
        UserWarning: MB is 0 on a diagram that is not pattern-only (no stick is drawn; for
            metrics from calculate_metrics(patternonly=True) use
            make_fig_axes(patternonly=True)). Not given if ax is not from make_fig_axes().

    Notes:
        Sticks are not clipped at the diagram's outer boundary. Without the outer ring, a long
        stick can reach past the page edge; saving with bbox_inches='tight' keeps all of it.

    Examples:
        Default style (red open circle and stick), no labels:
            mmd.add_markerstick(ax, metrics)
        Blue, with label "Case A" outward from the marker:
            mmd.add_markerstick(ax, metrics, markerstick_style={'color': 'blue'},
                                label_info={'text': 'Case A'})
        Square marker, thicker stick, two labels:
            mmd.add_markerstick(ax, metrics, markerstick_style={'marker': 's', 'linewidth': 3},
                                label_info=[{'text': 'Case A'},
                                            {'text': 'Run 1', 'position': 'inside'}])
        Thin marker edge ('linewidths'), thick stick ('linewidth'):
            mmd.add_markerstick(ax, metrics, markerstick_style={'linewidths': 0.5, 'linewidth': 4})
    """
    patternonly = getattr(ax, _PATTERNONLY_ATTR, None)
    geom = markerstick_geometry(
        metrics, outer_ring=getattr(ax, _OUTER_RING_ATTR, None), patternonly=bool(patternonly)
    )
    label_dicts = _label_dicts(label_info)
    _warn_if_zero_bias(patternonly, metrics['MBonSDQ'], stacklevel=2)
    return _draw_markerstick(
        ax,
        (geom.theta, geom.r),
        (geom.theta_end, geom.r_end),
        geom.rotation_deg,
        geom.mb_negative,
        markerstick_style,
        label_dicts,
    )


def add_markersticks(
    ax: Any,
    metrics: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    markerstick_style: dict[str, Any] | None = None,
    label_info: Sequence[str | dict[str, Any] | list[dict[str, Any]] | None] | None = None,
    color_by: str | Sequence[float] | None = None,
    color_label: str | None = None,
    cmap: str | Colormap = 'brightovergray',
    color_steps: int | bool | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    norm: Normalize | None = None,
    colorbar: bool = True,
    cax: Any | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
) -> MarkerSticks:
    """
    Add multiple markersticks to polar axes, optionally colored by a variable with a colorbar.

    Args:
        ax: Polar axes (e.g. from make_fig_axes()).
        metrics: Sequence of calculate_metrics() dicts, or a {label: metrics_dict} mapping.
            When a mapping is passed and label_info is None, its keys are used as default text
            labels (pass label_info=[None] * len(metrics) or list(metrics.values()) to omit
            labels).
        markerstick_style: Optional style dict applied to every markerstick (see
            add_markerstick()). With color_by, each stick's mapped RGBA color overrides 'color'
            (pass 'filled': True to also fill the marker face with that color).
        label_info: Optional sequence with one entry per markerstick: a string (shorthand for
            {'text': s}), a label dict, a list of label dicts, or None.
        color_by: Optional variable to color markersticks by: a metrics dict key (e.g. 'DIAS',
            'CC') or a sequence of numeric values of the same length as metrics. Non-finite
            values emit a UserWarning and are drawn in 'black'.
        color_label: Label for the colorbar; defaults to color_by when it is a metric key string.
        cmap: 'brightovergray' (default), 'brightovergray_colorblindfriendlier' (both also
            accept a '_r' suffix), any matplotlib colormap name, any colorcet name if colorcet
            is installed (e.g. 'fire', 'bmy', 'cet_rainbow'), or a Colormap instance.
        color_steps: None (default) for continuous colors; True for as many equal steps from
            vmin to vmax as the MSD/OSD grayscale bar has boxes (20 by default, and on a
            Taylor diagram); or the number of steps (e.g. 5 to 7 works well with
            'brightovergray_colorblindfriendlier'). Cannot be combined with norm.
        vmin: Lower bound of the color scale; defaults to the minimum finite value of color_by.
            Cannot be combined with norm.
        vmax: Upper bound of the color scale; defaults to the maximum finite value of color_by.
            Cannot be combined with norm.
        norm: Optional matplotlib Normalize instance (e.g. BoundaryNorm, TwoSlopeNorm). Cannot be
            combined with vmin, vmax, or color_steps.
        colorbar: Whether to attach a colorbar when color_by is given (default True). Set to
            False on subsequent calls that share the same color scale (warns if the scale
            differs from an existing colorbar on ax).
        cax: Optional Axes into which to draw the colorbar. By default a horizontal colorbar is
            placed below the MSD/OSD grayscale bar, matching the markersticks' alpha.
        colorbar_kwargs: Optional extra keyword arguments passed to fig.colorbar().

    Returns:
        MarkerSticks(markersticks, mappable, colorbar): list of MarkerStick results (one per
        metrics dict), the ScalarMappable (or None if color_by is None), and the Colorbar (or
        None if color_by is None or colorbar=False).

    Raises:
        TypeError: metrics, label_info or color_by has an invalid type.
        ValueError: lengths do not match, metrics are invalid or outside the diagram, a metrics
            dict has MB != 0 on a pattern-only diagram (make_fig_axes(patternonly=True)), norm
            is combined with vmin/vmax/color_steps, or color_steps/color limits are invalid.
            Nothing is drawn if any metrics dict is invalid.
        KeyError: color_by is a string key missing from a metrics dict.

    Warns:
        UserWarning: as add_markerstick(), for each metrics dict with MB = 0 on a diagram that
            is not pattern-only.
    """
    return _add_markersticks_bulk(
        ax,
        metrics,
        add_single=add_markerstick,
        validate_single=lambda m: markerstick_geometry(
            m,
            outer_ring=getattr(ax, _OUTER_RING_ATTR, None),
            patternonly=bool(getattr(ax, _PATTERNONLY_ATTR, None)),
        ),
        markerstick_style=markerstick_style,
        label_info=label_info,
        color_spec=(color_by, color_label, cmap, vmin, vmax, norm, color_steps),
        cb_spec=(colorbar, cax, colorbar_kwargs),
    )


def _coerce_bulk_label_info(
    label_info: Sequence[str | dict[str, Any] | list[dict[str, Any]] | None] | None,
    n_items: int,
) -> list[dict[str, Any] | list[dict[str, Any]] | None]:
    if label_info is None:
        return [None] * n_items
    if isinstance(label_info, (str, bytes)) or not isinstance(label_info, (Sequence, np.ndarray)):
        raise TypeError(
            'label_info must be None or a sequence of strings, dicts, lists of dicts, or None; '
            f'got {type(label_info).__name__}'
        )
    if len(label_info) != n_items:
        raise ValueError(
            f'label_info length ({len(label_info)}) must match metrics length ({n_items})'
        )
    coerced: list[dict[str, Any] | list[dict[str, Any]] | None] = []
    for item in label_info:
        spec = {'text': item} if isinstance(item, str) else item
        # validate upfront so bad label specs fail before drawing any markerstick
        _label_dicts(spec)
        coerced.append(spec)
    return coerced


def _n_color_steps(ax: Any, color_steps: int | bool | None) -> int | None:
    """Number of color steps, or None for continuous colors (see add_markersticks())."""
    if color_steps is None or (isinstance(color_steps, (bool, np.bool_)) and not color_steps):
        return None
    if isinstance(color_steps, (bool, np.bool_)):
        gs_ax = getattr(ax, _GRAYSCALE_BAR_AX_ATTR, None)
        return 20 if gs_ax is None else len(gs_ax.get_xticks()) - 1
    if not isinstance(color_steps, (int, np.integer)) or color_steps < 1:
        raise ValueError(f'color_steps must be None, True or an int >= 1, got {color_steps!r}')
    return int(color_steps)


def _resolve_mappable(
    color_by: str | Sequence[float],
    metrics_list: Sequence[Mapping[str, Any]],
    *,
    color_label: str | None,
    cmap: str | Colormap,
    vmin: float | None,
    vmax: float | None,
    norm: Normalize | None,
    n_steps: int | None,
) -> tuple[np.ndarray, ScalarMappable, str | None]:
    if norm is not None and (vmin is not None or vmax is not None):
        raise ValueError('Cannot pass vmin or vmax together with norm')
    if norm is not None and n_steps is not None:
        raise ValueError('Cannot pass color_steps together with norm')
    values, inferred_label = extract_color_values(color_by, metrics_list)
    cmap_obj = resolve_cmap(cmap)
    if norm is None:
        lo, hi = resolve_color_limits(values, vmin=vmin, vmax=vmax)
        norm_obj: Normalize = Normalize(vmin=lo, vmax=hi)
        if n_steps is not None:
            if lo == hi:
                pad = 0.1 if lo == 0.0 else 0.1 * abs(lo)
                lo, hi = lo - pad, hi + pad
            norm_obj = BoundaryNorm(np.linspace(lo, hi, n_steps + 1), n_steps, clip=True)
            colors = cmap_obj(np.linspace(0, 1, n_steps))
            cmap_obj = ListedColormap(colors, name=f'{cmap_obj.name}_{n_steps}')
    else:
        norm_obj = norm
    mappable = ScalarMappable(norm=norm_obj, cmap=cmap_obj)
    mappable.set_array(values)
    title = color_label if color_label is not None else inferred_label
    return values, mappable, title


def _scale_signature(mappable: ScalarMappable) -> tuple[Any, ...]:
    norm = mappable.norm
    bounds = getattr(norm, 'boundaries', None)
    bounds = None if bounds is None else tuple(bounds)
    return (mappable.cmap.name, type(norm), norm.vmin, norm.vmax, bounds)


def _colorbar_signature(mappable: ScalarMappable, label: str | None) -> tuple[Any, ...]:
    return (*_scale_signature(mappable), label)


def _auto_colorbar_rect(
    ax: Any, fig: Any, fontsize: float
) -> tuple[float, float, float, float] | None:
    fig_w, fig_h = fig.get_size_inches()
    scale = fontsize / 10.0
    cb_h_in = 0.18 * scale
    gs_ax = getattr(ax, _GRAYSCALE_BAR_AX_ATTR, None)
    if gs_ax is not None:
        gs_pos = gs_ax.get_position()
        gap_in = 0.72 * scale
        cb_y0_in = max(0.55 * scale, gs_pos.y0 * fig_h - gap_in - cb_h_in)
        return (gs_pos.x0, cb_y0_in / fig_h, gs_pos.width, cb_h_in / fig_h)
    taylor_opts = getattr(ax, '_mmd_taylor_options', None)
    if taylor_opts is not None:
        ax_pos = ax.get_position()
        if taylor_opts.get('left_quadrant'):
            box_bottom_in = ax_pos.y0 * fig_h + 0.25 * (ax_pos.width * fig_w)
        else:
            box_bottom_in = ax_pos.y0 * fig_h
        gap_in = 0.78 * scale
        cb_y0_in = max(0.45 * scale, box_bottom_in - gap_in - cb_h_in)
        cb_w = 0.80 * ax_pos.width
        cb_x0 = ax_pos.x0 + 0.5 * (ax_pos.width - cb_w)
        return (cb_x0, cb_y0_in / fig_h, cb_w, cb_h_in / fig_h)
    return None


def _attach_colorbar(
    ax: Any,
    mappable: ScalarMappable,
    label: str | None,
    *,
    cax: Any | None,
    colorbar_kwargs: dict[str, Any] | None,
) -> Colorbar:
    fig = ax.get_figure()
    fontsize = float(getattr(ax, _FONTSIZE_ATTR, LABEL_FONTSIZE))
    cb_kwargs = dict(colorbar_kwargs) if colorbar_kwargs else {}

    if cax is not None:
        cb = fig.colorbar(mappable, cax=cax, **cb_kwargs)
    else:
        sig = _colorbar_signature(mappable, label)
        prev = getattr(ax, _COLORBAR_ATTR, None)
        if prev is not None:
            prev_sig, prev_cb = prev
            if prev_sig == sig and prev_cb.ax in fig.axes:
                return prev_cb
            warnings.warn(
                'Replacing existing colorbar on ax with a different color scale; '
                'pass colorbar=False or cax=... to control multiple colorbars',
                UserWarning,
                stacklevel=4,
            )
            if prev_cb.ax in fig.axes:
                prev_cb.remove()

        rect = _auto_colorbar_rect(ax, fig, fontsize)
        if rect is not None:
            cb_ax = fig.add_axes(rect, zorder=0)
            cb_kwargs.setdefault('orientation', 'horizontal')
            cb = fig.colorbar(mappable, cax=cb_ax, **cb_kwargs)
        else:
            cb_kwargs.setdefault('orientation', 'horizontal')
            cb_kwargs.setdefault('pad', 0.10)
            cb_kwargs.setdefault('fraction', 0.04)
            cb = fig.colorbar(mappable, ax=ax, **cb_kwargs)
        setattr(ax, _COLORBAR_ATTR, (sig, cb))

    cb.ax.tick_params(labelsize=fontsize)
    if label:
        if cb.orientation == 'horizontal':
            cb.ax.set_title(label, fontsize=fontsize)  # above the bar, as for MSD/OSD
        else:
            cb.set_label(label, fontsize=fontsize)
    return cb


def _add_markersticks_bulk(
    ax: Any,
    metrics: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    add_single: Callable[..., MarkerStick],
    validate_single: Callable[[Mapping[str, Any]], Any],
    markerstick_style: dict[str, Any] | None,
    label_info: Sequence[str | dict[str, Any] | list[dict[str, Any]] | None] | None,
    color_spec: tuple[
        str | Sequence[float] | None,
        str | None,
        str | Colormap,
        float | None,
        float | None,
        Normalize | None,
        int | bool | None,
    ],
    cb_spec: tuple[bool, Any | None, dict[str, Any] | None],
) -> MarkerSticks:
    color_by, color_label, cmap, vmin, vmax, norm, color_steps = color_spec
    colorbar, cax, colorbar_kwargs = cb_spec
    metrics_list, dict_keys = normalize_metrics_input(metrics)
    effective_labels = dict_keys if (label_info is None and dict_keys is not None) else label_info
    coerced_labels = _coerce_bulk_label_info(effective_labels, len(metrics_list))

    color_vals: np.ndarray | None = None
    mappable: ScalarMappable | None = None
    cb_label: str | None = None
    if color_by is not None:
        color_vals, mappable, cb_label = _resolve_mappable(
            color_by,
            metrics_list,
            color_label=color_label,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            norm=norm,
            n_steps=_n_color_steps(ax, color_steps),
        )

    # validate every metrics dict before drawing any artists
    for m in metrics_list:
        validate_single(m)

    if color_vals is not None:
        bad_mask = ~np.isfinite(color_vals)
        if np.any(bad_mask):
            warnings.warn(
                f'{int(bad_mask.sum())} non-finite value(s) in color_by; '
                f'drawing in {_MISSING_COLOR!r}',
                UserWarning,
                stacklevel=3,
            )

    base_style = dict(markerstick_style) if markerstick_style is not None else {}
    drawn: list[MarkerStick] = []
    for i, m in enumerate(metrics_list):
        if mappable is not None and color_vals is not None:
            color_val = (
                mappable.to_rgba(color_vals[i]) if np.isfinite(color_vals[i]) else _MISSING_COLOR
            )
            stick_style = {**base_style, 'color': color_val}
        else:
            stick_style = dict(base_style) if base_style else None
        drawn.append(
            add_single(ax, m, markerstick_style=stick_style, label_info=coerced_labels[i])
        )

    cb: Colorbar | None = None
    if mappable is not None and len(metrics_list) > 0:
        if colorbar:
            cb_kwargs = {'alpha': drawn[0].marker.get_alpha(), **(colorbar_kwargs or {})}
            cb = _attach_colorbar(ax, mappable, cb_label, cax=cax, colorbar_kwargs=cb_kwargs)
        else:
            prev = getattr(ax, _COLORBAR_ATTR, None)
            if prev is not None:
                prev_sig, prev_cb = prev
                if prev_cb.ax in ax.get_figure().axes and prev_sig[:-1] != _scale_signature(
                    mappable
                ):
                    warnings.warn(
                        'color scale with colorbar=False does not match the existing colorbar '
                        'on ax; pass matching vmin/vmax (or norm), cmap, and color_steps so the '
                        'colorbar applies to both groups',
                        UserWarning,
                        stacklevel=3,
                    )

    return MarkerSticks(markersticks=drawn, mappable=mappable, colorbar=cb)


def _draw_markerstick(
    ax: Any,
    marker_xy: tuple[float, float],
    stick_end_xy: tuple[float, float],
    rotation_deg: float,
    mb_negative: bool,
    markerstick_style: dict[str, Any] | None,
    label_dicts: list[dict[str, Any]],
) -> MarkerStick:
    """
    Draw a markerstick from its geometry, for add_markerstick() of either diagram.

    marker_xy and stick_end_xy are (theta, r). rotation_deg turns the marker about its center
    and sets the labels' rotation: the marker's top, and the labels' out_offset, point away
    from the diagram's reference point (origin or star), and cw_offset runs clockwise about it.
    mb_negative mirrors the 'beside' preset (labels go opposite the stick).

    Returns:
        MarkerStick(marker, stick, labels), as add_markerstick().

    Raises:
        ValueError: a label's 'position' is not 'outside', 'inside' or 'beside'.
    """
    theta, r = marker_xy
    theta_end, r_end = stick_end_xy
    marker_overrides, stick_overrides, shared_color, marker_shape = _resolve_markerstick_style(
        markerstick_style
    )

    stick_zorder = stick_overrides.pop('zorder', 2)
    stick_props = {
        'linewidth': STICK_LINEWIDTH,
        'linestyle': '-',
        'color': shared_color,
        'alpha': ALPHA,
        **stick_overrides,
    }
    (stick,) = ax.plot(
        [theta, theta_end], [r, r_end], clip_on=False, zorder=stick_zorder, **stick_props
    )

    marker_zorder = marker_overrides.pop('zorder', 2)
    color_override = marker_overrides.pop('color', None)
    marker_defaults = {
        's': MARKER_SIZE**2,
        'facecolors': MARKER_FACECOLOR,
        'alpha': ALPHA,
        'edgecolors': color_override if color_override is not None else shared_color,
    }
    marker_props = {**marker_defaults, **marker_overrides}
    # rotate the marker about its centroid so its top points away from the reference point
    base_path = (
        MarkerStyle(marker_shape).get_path().transformed(MarkerStyle(marker_shape).get_transform())
    )
    centroid = _marker_centroid(base_path)
    m = MarkerStyle(
        marker_shape, transform=Affine2D().translate(*(-centroid)).rotate_deg(rotation_deg)
    )
    marker_artist = ax.scatter(
        [theta], [r], marker=m, clip_on=False, zorder=marker_zorder, **marker_props
    )
    # in the unrotated marker frame +y is outward and +x clockwise, as for the labels
    ccw_edge, cw_edge, in_edge, out_edge = _marker_extents_pt(
        base_path.transformed(Affine2D().translate(*(-centroid))),
        np.sqrt(marker_artist.get_sizes()[0]),
        marker_artist.get_linewidths()[0],
    )

    labels_artists = []
    if label_dicts:
        label_color = _default_label_color(
            marker_props['edgecolors'], marker_props['facecolors'], marker_props['alpha']
        )
        default_label_style = {
            'position': 'outside',
            'fontsize': LABEL_FONTSIZE,
            'color': label_color,
            'zorder': marker_zorder,
            'alpha': marker_props['alpha'],
        }
        for label_spec in label_dicts:
            label_spec = {**default_label_style, **label_spec.copy()}
            position = label_spec.pop('position', None)
            if position is not None:
                if position not in LABEL_POSITION_PRESETS:
                    raise ValueError(
                        "label_info 'position' must be 'outside', 'inside', or 'beside', "
                        f"got {position!r}"
                    )
                pos_props = dict(LABEL_POSITION_PRESETS[position])
                if position == 'beside' and mb_negative:  # opposite the stick
                    pos_props.update(ha='left', cw_offset=-pos_props['cw_offset'])
                label_spec = {**pos_props, **label_spec}  # label_spec keys win
            label_props = {**label_spec, 'rotation': rotation_deg}
            label_props.pop('text', None)
            fontsize = label_props['fontsize']
            for key, low, high in (
                ('out_offset', in_edge, out_edge),
                ('cw_offset', ccw_edge, cw_edge),
            ):
                shift = _edge_shift_pt(label_props.get(key, 0), fontsize, low, high)
                label_props[key] = shift / fontsize
            labels_artists.append(text_polar(ax, theta, r, label_spec['text'], **label_props))

    return MarkerStick(marker_artist, stick, labels_artists)


def _marker_centroid(path: Path) -> np.ndarray:
    """Center of a marker path: the area centroid of its outline if it is closed (last code
    CLOSEPOLY), else the center of its extents; (0, 0) for an empty path."""
    if not len(path.vertices):
        return np.zeros(2)
    if path.codes is not None and len(path.codes) and path.codes[-1] == Path.CLOSEPOLY:
        # shoelace formula over the outline, curves flattened at 1000x to follow them closely
        area2, moment = 0.0, np.zeros(2)
        for polygon in path.to_polygons(Affine2D().scale(1000)):
            p, q = polygon, np.roll(polygon, -1, axis=0)
            cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
            area2 += cross.sum()
            moment += ((p + q) * cross[:, None]).sum(axis=0)
        if area2:
            return moment / (3 * area2) / 1000
    ext = path.get_extents()
    return np.array([(ext.x0 + ext.x1) / 2, (ext.y0 + ext.y1) / 2])


def _marker_extents_pt(path: Path, size: float, edgewidth: float) -> tuple[float, ...]:
    """(x0, x1, y0, y1) of a marker as drawn about its point, in points, edge included: path in
    marker units (as drawn about the point), size and edgewidth in points."""
    pad = edgewidth / 2
    if not len(path.vertices):
        return -pad, pad, -pad, pad
    ext = path.get_extents()  # of the curves, not their control points
    return ext.x0 * size - pad, ext.x1 * size + pad, ext.y0 * size - pad, ext.y1 * size + pad


def _edge_shift_pt(offset: float, fontsize: float, low: float, high: float) -> float:
    """A label's shift from the marker center, in points, for an offset in multiples of fontsize:
    a nonzero offset is a gap beyond the marker's edge, at low (< 0) or high (> 0) points."""
    if offset > 0:
        return offset * fontsize + high
    if offset < 0:
        return offset * fontsize + low
    return 0.0


def _label_dicts(label_info: Any, where: str = 'label_info') -> list[dict[str, Any]]:
    """
    label_info (None, a dict or a list of dicts) as a list of dicts, each with a 'text' key.

    Raises:
        TypeError: label_info is not None, a dict or a list, or a list item is not a dict.
        ValueError: a dict has no 'text' key.
    """
    if label_info is None:
        return []
    if isinstance(label_info, dict):
        named = [(where, label_info)]
    elif isinstance(label_info, list):
        named = [(f'{where}[{i}]', item) for i, item in enumerate(label_info)]
    else:
        raise TypeError(
            f"{where} must be None, a dict or a list of dicts, got {type(label_info).__name__}"
        )
    for name, item in named:
        if not isinstance(item, dict):
            raise TypeError(f"{name} must be a dict, got {type(item).__name__}")
        if 'text' not in item:
            raise ValueError(f"{name} dict needs a 'text' key")
    return [item for _, item in named]


def _default_label_color(edgecolor: Any, facecolor: Any, alpha: float | None = None) -> Any:
    """
    Default marker-label color for add_markerstick() and add_labeledmarker_legend().

    The marker's edge color; if that is 'none' or fully transparent, its face color if
    visible; else 'k'. Visibility is judged as drawn: a non-None marker alpha replaces each
    color's own alpha.
    """
    edgecolor, facecolor = _single_color(edgecolor), _single_color(facecolor)
    if isinstance(edgecolor, str) and edgecolor == 'face':
        edgecolor = facecolor  # scatter's 'face' edge is drawn in the face color
    for color in (edgecolor, facecolor):
        if color is not None and to_rgba(color, alpha)[3] > 0:
            return color
    return 'k'


def _single_color(color: Any) -> Any:
    """A marker's one color: the first entry of a color sequence (e.g. ['g'] or a 1x4 RGBA array),
    since each markerstick is a single-point scatter; None for an empty sequence."""
    if color is None or isinstance(color, str) or is_color_like(color):
        return color
    return color[0] if len(color) else None


def _resolve_markerstick_style(
    markerstick_style: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    """
    Split a markerstick_style dict into marker (ax.scatter) and stick (ax.plot) kwargs.

    Args:
        markerstick_style: Optional dict. Flat keys are routed:
            - marker only: 'marker' (shape string), 's', 'markersize', 'linewidths',
              'facecolors', 'edgecolors', 'c', 'cmap', 'norm', 'vmin', 'vmax', 'colorizer';
            - stick only: 'linestyle'/'ls', 'linewidth'/'lw', 'dashes', 'drawstyle'/'ds',
              'fillstyle', 'gapcolor', 'markevery', 'dash_capstyle', 'solid_capstyle',
              'dash_joinstyle', 'solid_joinstyle';
            - all others (e.g. 'color', 'alpha', 'zorder'): both.
            'marker' and 'stick' sub-dicts are merged last, overriding flat keys. 'markersize'
            (points) becomes s = markersize**2 unless 's' is also given, in which case it is
            dropped.

    Returns:
        (marker_props, stick_props, shared_color, marker_shape): kwargs for ax.scatter(),
        kwargs for ax.plot(), the flat 'color' (default 'r'), and the marker shape (default
        'o').
    """
    # marker-describing keys and scatter-only kwargs (Line2D rejects e.g. 'edgecolors', 'c')
    marker_only_keys = frozenset(
        {
            'marker',
            's',
            'markersize',
            'linewidths',
            'facecolors',
            'edgecolors',
            'c',
            'cmap',
            'norm',
            'vmin',
            'vmax',
            'colorizer',
        }
    )
    # 'linewidth' is the stick width; 'linewidths' (above) is the marker edge width
    stick_only_keys = frozenset(
        {
            'linestyle',
            'ls',
            'linewidth',
            'lw',
            'dashes',
            'drawstyle',
            'ds',
            'fillstyle',
            'gapcolor',
            'markevery',
            'dash_capstyle',
            'solid_capstyle',
            'dash_joinstyle',
            'solid_joinstyle',
        }
    )
    style = markerstick_style.copy() if markerstick_style else {}
    filled = bool(style.pop('filled', False))
    explicit_marker_ov: dict[str, Any] = (
        style.pop('marker', {}) if isinstance(style.get('marker'), dict) else {}
    )
    explicit_stick_ov: dict[str, Any] = (
        style.pop('stick', {}) if isinstance(style.get('stick'), dict) else {}
    )
    shared_color = style.get('color', MARKERSTICK_COLOR)
    marker_props: dict[str, Any] = {}
    stick_props: dict[str, Any] = {}
    for k, v in style.items():
        if k in marker_only_keys:
            marker_props[k] = v
        elif k in stick_only_keys:
            stick_props[k] = v
        else:
            marker_props[k] = v
            stick_props[k] = v
    if filled and 'facecolors' not in marker_props:
        marker_props['facecolors'] = shared_color
    marker_props.update(explicit_marker_ov)
    stick_props.update(explicit_stick_ov)
    if 'markersize' in marker_props and 's' not in marker_props:
        marker_props['s'] = float(marker_props.pop('markersize')) ** 2
    else:
        marker_props.pop('markersize', None)
    marker_shape = marker_props.pop('marker', MARKER_SHAPE)
    return marker_props, stick_props, shared_color, marker_shape
