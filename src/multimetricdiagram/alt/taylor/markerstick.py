"""Markersticks on the Taylor diagram: add_markerstick(), add_markersticks()."""

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from matplotlib.colors import Colormap, Normalize

from ..._geometry import taylor_markerstick_geometry
from ...markerstick import (
    MarkerStick,
    MarkerSticks,
    _add_markersticks_bulk,
    _draw_markerstick,
    _label_dicts,
)
from .axes import _OPTIONS_ATTR


def add_markerstick(
    ax: Any,
    metrics: dict[str, float],
    *,
    markerstick_style: dict[str, Any] | None = None,
    label_info: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> MarkerStick:
    """
    Add a markerstick (marker, stick, optional text labels) for one metrics dict to a Taylor
    diagram.

    The marker is at radius MSD/OSD (MSD with normalized=False) and angle arccos(CC), so its
    distance from the star is URMSD/OSD (URMSD). The stick, of length |MB/OSD| (|MB|), is
    tangent to the circle about the star through the marker: clockwise about the star if
    MB > 0 (rightward for a marker above the star), counterclockwise if MB < 0; with ddof = 0
    it ends on the circle of RMSD/OSD (RMSD). For a marker at the star (URMSD = 0) the stick
    is horizontal, rightward if MB > 0. The marker is rotated so its top points away from the
    star, and labels are rotated parallel to the stick.

    Args:
        ax: Polar axes from taylor.make_fig_axes().
        metrics: Dict returned by taylor.calculate_metrics(); CC must be >= 0 if make_fig_axes()
            drew the diagram without the left quadrant (see its metrics and left_quadrant
            arguments).
        markerstick_style: As in the top-level add_markerstick() (same defaults).
        label_info: As in the top-level add_markerstick() (same defaults), with label
            'position' 'outside' (default) away from the star, 'inside' toward it and
            'beside' opposite the stick; nonzero offsets are gaps from the marker's edge
            (presets 0.1 x fontsize).

    Returns:
        MarkerStick(marker, stick, labels): the PathCollection from ax.scatter(), the Line2D
        from ax.plot(), and a list of PathPatch labels (one per label dict). It unpacks like the
        earlier 3-tuple: marker, stick, labels = taylor.add_markerstick(...).

    Raises:
        ValueError: ax is not from taylor.make_fig_axes(); metrics is incomplete or inconsistent;
            CC < 0 on a diagram without the left quadrant (pass all the metrics to
            make_fig_axes(), or use its left_quadrant=True); with normalized=False,
            metrics['OSD'] differs from the diagram's osd; the diagram is pattern-only but MB is
            not 0; or a label dict is invalid.
        TypeError: label_info, or an item in it, has the wrong type.

    Warns:
        UserWarning: the marker's radius is beyond the diagram's r_max (it is still drawn;
            re-run make_fig_axes() with a larger r_max). Sticks may extend past the arc.
            MB is 0 on a diagram that is not pattern-only (no stick is drawn; for metrics from
            calculate_metrics(patternonly=True) use make_fig_axes(patternonly=True)).
    """
    options = getattr(ax, _OPTIONS_ATTR, None)
    if options is None:
        raise ValueError("ax must be the polar axes returned by taylor.make_fig_axes()")
    label_dicts = _label_dicts(label_info)
    geom = taylor_markerstick_geometry(
        metrics,
        left_quadrant=options['left_quadrant'],
        normalized=options['normalized'],
        star_r=options['star_r'],
        patternonly=options['patternonly'],
    )
    if not options['patternonly'] and metrics['MBonOSD'] == 0:
        warnings.warn(
            "metrics has MB = 0 (as from calculate_metrics(patternonly=True)), so there is no "
            "stick; for a pattern-only diagram use make_fig_axes(patternonly=True)",
            UserWarning,
            stacklevel=2,
        )
    if geom.r > options['r_max'] * (1 + 1e-9):
        warnings.warn(
            f"marker at radius {geom.r:.3g} is beyond r_max={options['r_max']:g}; re-run "
            "make_fig_axes() and pass a larger r_max value",
            UserWarning,
            stacklevel=2,
        )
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
    Add multiple markersticks to a Taylor diagram, optionally colored by a variable with a
    colorbar.

    Args:
        ax: Polar axes from taylor.make_fig_axes().
        metrics: Sequence of taylor.calculate_metrics() dicts, or a {label: metrics_dict} mapping.
            When a mapping is passed and label_info is None, its keys are used as default text
            labels (pass label_info=[None] * len(metrics) or list(metrics.values()) to omit
            labels).
        markerstick_style: Optional style dict applied to every markerstick (as in the top-level
            add_markersticks()).
        label_info: Optional sequence with one entry per markerstick: a string (shorthand for
            {'text': s}), a label dict, a list of label dicts, or None.
        color_by: Optional variable to color markersticks by: a metrics dict key or a sequence
            of numeric values of the same length as metrics. Non-finite values emit a UserWarning
            and are drawn in 'black'.
        color_label: Label for the colorbar; defaults to color_by when it is a metric key string.
        cmap: 'brightovergray' (default), 'brightovergray_colorblindfriendlier' (both also
            accept a '_r' suffix), any matplotlib colormap name, any colorcet name if colorcet
            is installed (e.g. 'fire', 'bmy', 'cet_rainbow'), or a Colormap instance.
        color_steps: None (default) for continuous colors; True for 20 equal steps from vmin to
            vmax; or the number of steps (e.g. 5 to 7 works well with
            'brightovergray_colorblindfriendlier'). Cannot be combined with norm.
        vmin: Lower bound of the color scale; cannot be combined with norm.
        vmax: Upper bound of the color scale; cannot be combined with norm.
        norm: Optional matplotlib Normalize instance; cannot be combined with vmin, vmax, or
            color_steps.
        colorbar: Whether to attach a colorbar when color_by is given (default True). Set to
            False on subsequent calls that share the same color scale (warns if the scale
            differs from an existing colorbar on ax).
        cax: Optional Axes into which to draw the colorbar. By default a horizontal colorbar is
            placed below the Taylor diagram's horizontal axis titles, matching the markersticks'
            alpha.
        colorbar_kwargs: Optional extra keyword arguments passed to fig.colorbar().

    Returns:
        MarkerSticks(markersticks, mappable, colorbar), as the top-level add_markersticks().
    """
    options = getattr(ax, _OPTIONS_ATTR, None)
    if options is None:
        raise ValueError("ax must be the polar axes returned by taylor.make_fig_axes()")
    return _add_markersticks_bulk(
        ax,
        metrics,
        add_single=add_markerstick,
        validate_single=lambda m: taylor_markerstick_geometry(
            m,
            left_quadrant=options['left_quadrant'],
            normalized=options['normalized'],
            star_r=options['star_r'],
            patternonly=options['patternonly'],
        ),
        markerstick_style=markerstick_style,
        label_info=label_info,
        color_spec=(color_by, color_label, cmap, vmin, vmax, norm, color_steps),
        cb_spec=(colorbar, cax, colorbar_kwargs),
    )
