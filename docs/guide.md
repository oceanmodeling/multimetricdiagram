# User Guide & Notes

## Purposes of Functions

=== "Matplotlib"

    Main functions (`import multimetricdiagram as mmd`):

    `calculate_metrics()`
    : Compute metrics from model-observation pairs (scalar or vector)

    `make_fig_axes()`
    : Generate figure, main polar axes, legend container axes above

    `add_markerstick()`
    : Add markerstick to polar axes, metrics for a model-observation pair

    `add_markersticks()`
    : Add multiple markersticks at once, optionally colored by a variable with a colorbar

    `adjust_markerstick_labels()`
    : Reposition markerstick labels to minimize overlap

    `add_labeledmarker_legend()`
    : Add a marker legend, optionally with text labels on markers

    The `text_polar()` helper function (see [Helper Functions](#helper-functions) below) is public on purpose, as matplotlib's `ax.text()` with rotation is unreliable on polar axes. The package draws its rotated text (markerstick labels and the text on and around the polar axes) with `text_polar()` instead. It is public so that users can add their own rotated annotations to the diagram the same way.

=== "Bokeh"

    Main functions (`from multimetricdiagram import bokeh as mmd_bokeh`):

    `calculate_metrics()` *(from top-level `multimetricdiagram`)*
    : Compute metrics from model-observation pairs (scalar or vector)

    `make_figure()`
    : Create an interactive 1:1 Bokeh multimetric diagram figure (with optional MSD/OSD grayscale bar key)

    `add_markersticks()` / `add_markerstick()`
    : Add one or a group of markersticks as a `ColumnDataSource` with hover tooltips, optional colormapping, and click-to-hide legend entry

    `make_colormap()`
    : Create a shared `BokehColorMap` to color markersticks across one or more groups with a single colorbar

    `save()`
    : Save a Bokeh multimetric diagram as a standalone HTML file

    `get_polar_figure()`
    : Return the inner polar Bokeh figure from either a figure or a `Column` layout

### Metrics & Circular Variables

`calculate_metrics(model, observation, period=None, ...)` takes arrays of shape `(n,)` for scalars or `(n, 2)` for vectors (e.g. east and north components), of equal shape and with no `NaN` or `inf` values, and returns a dict of metrics; see the [API Reference](reference/python-api.md) for the full list and definitions. Circular scalar variables such as a phase angle can be handled (for any input range e.g. -180 to 180 deg, 0 to 360 deg, 1 to 12 months) by passing the `period` (`period=360` for degrees, `2*np.pi` for radians, `24` for hour of day): observations are taken as angles from their circular mean and the model-observation differences use within-cycle distances.

With `patternonly=True`, `calculate_metrics()` sets the bias to zero: `MB` and `MBonSDQ` are 0, and `RMSD` and `RMSDonSDQ` take their zero-bias values, `URMSD` and `URMSDonSDQ` times `sqrt((n - ddof)/n)` (equal to them with `ddof=0`). The other metrics are unchanged, so each marker is where it is with `patternonly=False`. `DIAS` is also unchanged and still includes the bias, so it can be shown on a pattern-only diagram, e.g. with `add_markersticks(..., color_by='DIAS')`. See [Pattern-only diagram](#customizing-make_fig_axes) below.

### Customizing `make_fig_axes()`

`make_fig_axes(metrics, *, outer_ring=None, patternonly=False, return_artists=False, **overrides)` requires `metrics`, a list or tuple of `calculate_metrics()` dicts (`[]` for a blank diagram).

**Outer ring.** The diagram has two parts: an **inner sector** (URMSD/SDQ ≤ 1), where CC ≥ 0, and an **outer ring** around it (1 < URMSD/SDQ ≤ √2), where CC < 0. The outer ring is only useful when at least one model-observation pair is anti-correlated (CC < 0). When it is omitted, the inner sector is drawn larger to fill the same page width, so the result is not a crop of the full diagram: the whole background is rescaled to the page.

The `outer_ring` argument controls this choice:

- `outer_ring=None` (default, automatic): draw the outer ring if `metrics` is empty or any dict in it has CC < 0. A CC that is negative only by rounding (≥ -1e-12) counts as 0 and does not add the ring.
- `outer_ring=True`: always draw it, whatever `metrics` contains.
- `outer_ring=False`: never draw it. `make_fig_axes()` itself does not reject a CC < 0 metric, but `add_markerstick()` raises an error if one is added to a diagram without the outer ring.

Pass the metrics for every markerstick you plan to add, so the automatic choice sees them all; if more may come later, use `outer_ring=True`. Without the outer ring, `r = 1` is both the outer boundary and the CC = 0 contour. Sticks are not clipped there: a long one can pass `r = 1` and cross the markerstick keys or the page edge; saving with `bbox_inches='tight'` keeps all of it.

The Taylor diagram's `make_fig_axes()` (`multimetricdiagram.alt.taylor`) works the same way, with `left_quadrant` in place of `outer_ring`: the **right quadrant** (CC ≥ 0) is always drawn, and the **left quadrant** (CC < 0) is drawn or omitted by the same rule. It also uses `metrics` to choose the outer radius.

**Pattern-only diagram.** For comparisons where bias is not of interest, or is presented separately, pass `patternonly=True` to both `calculate_metrics()` and `make_fig_axes()` (see [Ex 3](examples.md#ex-3-pattern-only-diagram)). The markers then have no sticks; `make_fig_axes()` omits the two markerstick keys, and its radial label is `URMSD/SDQ` alone, in the same place as that line of the default `RMSD/SDQ, URMSD/SDQ` label. With `return_artists=True`, `'markerstick_keys'` is an empty list. Mismatches are caught: `make_fig_axes(patternonly=True)` raises an error if any dict in `metrics` has `MB` ≠ 0, and so do `add_markerstick()` and `add_markersticks()` on a pattern-only diagram, before anything is drawn; on a default diagram they warn for a metrics dict with `MB` = 0 (as from `calculate_metrics(patternonly=True)`), which has no stick. The Taylor diagram's functions have the same option, with the same meaning (see [Ex 8](examples.md#ex-8-taylor-diagram)).

The `**overrides` are settings that replace the defaults: `figsize_inch`, `margins_t_b_l_r_inch`, `vgap_legend_rel_polar_inch`, `fontsize`, and the dicts `grid_info` and `vdcc_info` (e.g. line widths of gridlines and CC contours). See its docstring in the [API Reference](reference/python-api.md) for the valid keys; an unknown name raises an error that lists them. With `return_artists=True` it also returns a dict of the background artists, for fine-tuning (see [Notes About the Code](#notes-about-the-code)).

### Interactive Bokeh Backend

An optional interactive backend is available under `multimetricdiagram.bokeh` (with Taylor diagrams under `multimetricdiagram.bokeh.alt.taylor`) when installed with `pip install multimetricdiagram[bokeh]`. It shares the same underlying geometry, validation, `outer_ring` / `left_quadrant` rules, `markerstick_style` naming, built-in colormaps (`'brightovergray'` default, `'brightovergray_colorblindfriendlier'`, plus Bokeh/Matplotlib/optional `colorcet` palettes), `color_steps`, and `color_by` concepts as the Matplotlib API, while providing zoom/pan, hover tooltips for all metrics, click-to-hide group legends, and standalone HTML export via `save()`.

## Notes About the Code

### Input Data Conditioning

!!! warning "No NaN or Inf Values"
    The user must condition the incoming data to exclude `NaN` and `inf` values.

### Grayscale Background & Markerstick Colors

Background elements of the plot are all in black/white or grayscale, including the main polar axes with shading to indicate MSD/OSD values and white contours to indicate CC values, and the MSD/OSD grayscale bar key at the bottom below the polar axes. This is intentional, such that the markersticks that indicate model-observation comparisons can be colored so they are more easily distinguished against the background. Using black or gray markersticks is possible but not recommended.

To color a group of markersticks by a metric key (e.g. `color_by='DIAS'`) or an additional numeric variable (e.g. station depth), use `add_markersticks()` with `color_by`, `color_label`, `cmap`, `color_steps`, `vmin`, `vmax` (or `norm`). Two built-in colormaps avoid pale yellows and greens so thin, transparent markersticks stay legible over the gray shading: `'brightovergray'` (the default) and `'brightovergray_colorblindfriendlier'` (which works well with `color_steps=5` to `7`). Any matplotlib colormap name, any `colorcet` colormap name (if `colorcet` is installed, e.g. `'fire'`, `'bmy'`, `'cet_rainbow'`), or a `Colormap` instance is also accepted, and `color_steps=True` matches the number of boxes in the `MSD/OSD` grayscale bar (20 by default). A horizontal colorbar is placed automatically below the `MSD/OSD` grayscale bar (or below the horizontal axis titles on a Taylor diagram) with its label above the bar and the same transparency as the markersticks, and can be customized via `cax` and `colorbar_kwargs` or suppressed on subsequent groups sharing the same scale with `colorbar=False` (see [Ex 7](examples.md#ex-7-color-markersticks-by-an-additional-variable)).

### Figure Sizing, Layout & DPI

The plot layout, spacing of graphical elements, and default fontsizes are tailored to work well for the default figure size of a full 8.5×11 inch page (US standard), with 1" margins at top and bottom and 0.5" left and right margins. In order to allow for multiple model-observation pairs to be presented on the diagram such that all remain legible, the plot elements nearly always will require most of the full page, to allow the polar axes to be sufficiently large. Changing the figure size, for example making it smaller by ~50% such that more than one multimetric diagram could be arranged on a single page, may yield legible results for simple cases with few model-observation pairs; however if attempting this be aware that it will mean some background elements are less legible and/or overlap, and will require some potentially extensive fine-tuning.

The first tools for that are `make_fig_axes()`'s settings (`fontsize`, `margins_t_b_l_r_inch`, `grid_info`, `vdcc_info`). `make_fig_axes(metrics, return_artists=True)` also returns a dict of the background artists, grouped by kind (e.g. `'circular_gridlines'`, `'shading'`, `'cc_contours'`, `'markerstick_keys'`, `'grayscale_bar_ax'`; see its docstring for all keys), so they can be restyled or removed. `add_markerstick()`, `add_labeledmarker_legend()` and `text_polar()` return the artists they draw (`add_markerstick()` as a named tuple, `MarkerStick(marker, stick, labels)`, which unpacks like a 3-tuple), and `adjust_markerstick_labels()` returns the labels it moved, each with its leader line.

The layout does not depend on `dpi`. `plt.savefig()` without `dpi` uses matplotlib's default resolution (100 dpi: an 850×1100-pixel PNG at the default page size); pass `dpi=300` or more for clear images, as the usage examples do.

### Labels & De-crowding

Label text (the `'text'` in `label_info`, and legend entry labels) can be any object, such as a number; it is converted with `str()`, and `None` gives no label. Crowding of labeled markersticks can be mitigated by adjusting the label positions using the `'position'` key in `label_info`, and/or by adjusting the markerstick styles to make them more distinguishable, for example by using different colors and transparencies, marker shapes, and/or stick linestyles. Crowding can also be reduced by calling `adjust_markerstick_labels()` (see [Ex 6](examples.md#ex-6-vector-inputs-crowded-markersticks)). This function is meant to be called after all `add_markerstick()` calls are complete (calling it again starts over from the preset positions). It leaves labels that overlap nothing at their preset positions, moves each overlapping label to a nearby clear spot (preserving its stick-aligned rotation), and draws a thin leader line back to the marker wherever a label is moved. Leader lines may cross the diagram's gridlines but do not run along them, where they would be hard to see, unless no other spot is available. Its placement approach was originally built on [textalloc](https://github.com/ckjellson/textalloc) by Christoffer Kjellson.

### Legends

Matplotlib's own built-in legend functions (e.g. `ax.legend()`, `fig.legend()`) can be used instead of `add_labeledmarker_legend()`, and are simpler and more direct whenever the legend does not need to include text labels drawn on the markersticks themselves (e.g. all keys in the legend are unadorned markers — see [Ex 1](examples.md#ex-1-single-group-default-style)). Use `add_labeledmarker_legend()` specifically when the markersticks on the polar plot must carry their own text labels (via `add_markerstick()`'s `label_info`) and the legend needs to explain what those labels mean, annotating a representative marker's label placement/meaning within each legend entry (which is beyond what matplotlib's built-in legend functions can do — see [Ex 2](examples.md#ex-2-one-label-per-markerstick-labeled-marker-legend)–[Ex 6](examples.md#ex-6-vector-inputs-crowded-markersticks)).

## Package Layout

```text
src/multimetricdiagram/
    __init__.py      public API: the six main functions, plus text_polar()
    metrics.py       calculate_metrics()
    axes.py          make_fig_axes()
    markerstick.py   add_markerstick(), add_markersticks(), _resolve_markerstick_style()
    labels.py        adjust_markerstick_labels() and geometry helpers
    legend.py        add_labeledmarker_legend() and label-position helpers
    _geometry.py     shared non-drawing geometry, validation, and color-value helpers
    _colormaps.py    built-in colormaps for color_by ('brightovergray', colorblind-friendlier)
    _text.py         text_polar() (helper; also public)
    _defaults.py     shared default style values
    alt/             other material, including Taylor diagrams (multimetricdiagram.alt.taylor)
    bokeh/           optional interactive Bokeh backend (mmd.bokeh, mmd.bokeh.alt.taylor)
```

Outside `src/`, `usage_examples/` holds the runnable usage examples and `docs/` the documentation source and figures; neither is installed with the package.

## Helper Functions

Grouped by module; see [Package Layout](#package-layout).

- **`_geometry.py`**
    - `markerstick_geometry()`, `taylor_markerstick_geometry()` — Polar/Cartesian marker and stick endpoints, rotation angles, and `outer_ring`/`left_quadrant` checks; used by `markerstick`, `alt.taylor.markerstick`.
    - `resolve_outer_ring()`, `resolve_left_quadrant()`, `check_patternonly_metrics()`, `resolve_taylor_scale()`, `auto_taylor_r_max()`, `nice_radius_ticks()` — Automatic diagram-extent and scale validation; used by `axes`, `alt.taylor.axes`.
    - `check_patternonly_flag()`, `check_patternonly_markerstick()` — Check that `patternonly` is a bool, and that a markerstick on a pattern-only diagram has `MB` = 0; used by `metrics`, `axes`, `markerstick` and their `alt.taylor` counterparts.
    - `vd()`, `cc()`, `fmt_tick_k()`, `msd_on_osd_ticks()` — Analytic `|VD|`/`CC` evaluation and grayscale-bar tick formatting; used by `axes`.
    - `normalize_metrics_input()`, `extract_color_values()`, `resolve_color_limits()` — Input normalization and `color_by` limit extraction; used by `markerstick`.
- **`_colormaps.py`**
    - `COLORMAPS`, `resolve_cmap()` — Built-in colormaps (`'brightovergray'`, `'brightovergray_colorblindfriendlier'`, plus `'_r'` reversed variants) with fallback to matplotlib's registry and optional `colorcet` colormaps; used by `markerstick`.
- **`_text.py`**
    - `text_polar()` — Rotated text at a polar position, drawn as a path; public (see the note under [Purposes of Functions](#purposes-of-functions)); used by `add_markerstick`, `make_fig_axes`.
    - `_PolarTextPatch` (class) — The patch `text_polar()` returns; recomputes its transform at each draw.
- **`metrics.py`**
    - `_check_spread()` — Check that SDQ can be computed (no underflow or overflow); used by `calculate_metrics`.
    - `_set_zero_bias()` — Set the bias to zero for `patternonly=True` (`MB` = 0, `RMSD` its zero-bias value); used by `calculate_metrics` and `alt.taylor.calculate_metrics`.
- **`axes.py`**
    - `_outer_ring()`, `_radius_scale()` — Check `metrics` and `outer_ring` and choose whether to draw the outer ring; adjust radii for that choice, so background elements keep their place on the page; used by `make_fig_axes`.
    - `_check_axes_sizes()`, `_vd()`, `_cc()`, `_fmt_tick_k()` — Axes-size check, |VD| and CC at diagram positions, grayscale bar tick labels; used by `make_fig_axes`.
    - `_draw_polar_grid_and_reference_lines()`, `_draw_sector_text_and_cc_caption()`, `_draw_vd_shading_and_cc_contours()`, `_draw_markerstick_keys()`, `_draw_msdosd_grayscale_bar()` — Draw the diagram's background elements and MSD/OSD grayscale bar; used by `make_fig_axes`.
- **`markerstick.py`**
    - `MarkerStick`, `MarkerSticks` (classes) — Named tuples returned by `add_markerstick` and `add_markersticks`.
    - `_add_markersticks_bulk()`, `_coerce_bulk_label_info()`, `_n_color_steps()`, `_resolve_mappable()`, `_scale_signature()`, `_colorbar_signature()`, `_auto_colorbar_rect()`, `_attach_colorbar()` — Bulk markerstick drawing, stepped/continuous color mapping, and automatic colorbar placement/reuse; used by `add_markersticks` and `alt.taylor.add_markersticks`.
    - `_draw_markerstick()` — Draw a marker, its stick and its labels at given positions; used by `add_markerstick`.
    - `_warn_if_zero_bias()` — Warn for a markerstick with `MB` = 0 on a diagram that is not pattern-only; used by `add_markerstick` and `alt.taylor.add_markerstick`.
    - `_resolve_markerstick_style()` — Handle defaults and overrides for markerstick styling; used by `add_markerstick`, `add_labeledmarker_legend`.
    - `_default_label_color()`, `_single_color()` — Default marker-label color (marker edge color; face color if the edge is invisible; else black); used by `add_markerstick`, `add_labeledmarker_legend`.
    - `_label_dicts()` — Check `label_info` and return it as a list of label dicts; used by `add_markerstick`, `add_labeledmarker_legend`.
    - `_marker_centroid()` — Center of a marker shape (area centroid if closed, else center of its extents); used by `add_markerstick`, `make_fig_axes`.
    - `_marker_extents_pt()`, `_edge_shift_pt()` — Marker extents in points, and label shifts measured as gaps from the marker edge; used by `add_markerstick`, `add_labeledmarker_legend`.
- **`labels.py`** *(all used by `adjust_markerstick_labels`)*
    - `_obstacles()`, `_Scene` (class), `_scene()`, `_sector_test()` — The diagram's fixed elements that labels avoid, and the plotted sector labels must stay inside.
    - `_label_quad()`, `_hits()`, `_overlaps()`, `_fewest_overlaps()`, `_clear_labels()` — A label's rotated box, overlap tests, and the labels that already overlap nothing (left in place).
    - `_candidate_shifts()`, `_ring_shifts()`, `_best_spot()` — Candidate spots for a moved label (rings around its marker, then a grid) and the choice among them.
    - `_has_leader()`, `_leader()`, `_leader_crosses()`, `_gridlines()`, `_along_line()`, `_along_gridline()`, `_along_own_stick()`, `_exit_fraction()` — Leader lines: whether one is needed, where it starts, what it crosses, and keeping it from running along its own stick or a gridline.
    - `_grown()`, `_convex_hull()`, `_convex_overlap()` — Geometry for the overlap tests.
- **`legend.py`** *(all used by `add_labeledmarker_legend`)*
    - `_resolve_legend_label_props()` — Apply label position presets.
    - `_LabeledMarkerHandler` (class), `_text_renderer()`, `_text_extent_pt()`, `_line_marker_extents_pt()`, `_marker_half_extent_pt()`, `_kwarg_or_rc()`, `_blank_title()`, `_layout_for_labels()` — Legend handler that draws each row's marker labels, text measurement without drawing, and legend spacing that fits the labels.
