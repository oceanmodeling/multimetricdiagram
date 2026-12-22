# Usage Examples

!!! tip "DPI & Interactive Output"
    For Matplotlib, save figures at `dpi=300` or more for clear images (the layout does not depend on `dpi`; matplotlib's default is 100 dpi). For interactive web output with hover tooltips, zoom/pan, and click-to-hide legends (install with `pip install "multimetricdiagram[bokeh]"`), switch to the **Bokeh** tab on any example below (switching one tab switches all tabs across the page).

The examples use these lists, one entry per station: `stnslist` (station names), `depth` (bottom depths), `TempSurfaceMod`/`TempSurfaceObs` and `TempBottomMod`/`TempBottomObs` (temperature time series, arrays of shape `(n,)`), and `CurrentSurfaceMod`/`CurrentSurfaceObs` (velocity time series, arrays of shape `(n, 2)`). Runnable versions are in the `usage_examples` folder: `example1.py` to `example8.py` (Matplotlib) and `example_bokeh1.py`, `example_bokeh3.py` to `example_bokeh8.py` (Bokeh), with synthetic data from `example_data.py`. Run them from that folder, e.g. `python example1.py` or `python example_bokeh1.py`; each saves its plot there (`example1.png`, `example_bokeh1.html`, ...).

In every example the metrics are computed first, then passed to `make_fig_axes()` (Matplotlib) or `make_figure()` (Bokeh). In Ex 1 to 7 it uses them to omit the diagram's outer ring (CC < 0) when no CC is negative, which leaves more room for the markersticks. In Ex 8 it uses them in the same way for the Taylor diagram's left quadrant (CC < 0).

## Ex 1: Single Group, Default Style

One group of model-observation pairs; default marker style, no marker labels; legend above the diagram. No CC is negative, so the outer ring is omitted.

=== "Matplotlib"

    ```python
    import multimetricdiagram as mmd

    metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
    fig, ax_polar, ax_legend = mmd.make_fig_axes(metrics)
    for m in metrics:
        ms = mmd.add_markerstick(ax_polar, m)
    ax_legend.legend([ms.marker], ['Near-Surface Temperature'], loc='center')
    fig.savefig('example1.png', dpi=300)
    ```

    ![Example 1: Single group of near-surface temperature markersticks, default style](assets/example1.png)

=== "Bokeh"

    ```python
    import multimetricdiagram as mmd
    from multimetricdiagram import bokeh as mmd_bokeh

    metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
    fig = mmd_bokeh.make_figure(metrics, title='Near-Surface Temperature')
    mmd_bokeh.add_markersticks(fig, metrics, labels=stnslist, group='Near-Surface Temperature')
    mmd_bokeh.save(fig, 'example_bokeh1.html', title='Multimetric Diagram - Ex 1')
    ```

    <iframe
      src="assets/example_bokeh1.html"
      width="100%"
      height="780"
      style="border:none;"
      loading="lazy">
    </iframe>

## Ex 2: One Label per Markerstick & Labeled-Marker Legend

Same as Ex 1, but: one label per markerstick; labeledmarker legend.

=== "Matplotlib"

    ```python
    import multimetricdiagram as mmd

    metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
    fig, ax_polar, ax_legend = mmd.make_fig_axes(metrics)
    for stn, m in zip(stnslist, metrics):
        mmd.add_markerstick(ax_polar, m, label_info={'text': stn})
    legend_entry = {'label': 'Near-Surface Temperature', 'label_info': {'text': 'StnID'}}
    mmd.add_labeledmarker_legend(ax_legend, legend_entry, loc='center')
    fig.savefig('example2.png', dpi=300)
    ```

    ![Example 2: Single group with one label per markerstick and labeled-marker legend](assets/example2.png)

=== "Bokeh"

    In Bokeh, per-markerstick labels are displayed interactively via hover tooltips by passing `labels=stnslist` to `add_markersticks()` (same code and plot as Ex 1), so static text labels around markers are not needed.

    ```python
    import multimetricdiagram as mmd
    from multimetricdiagram import bokeh as mmd_bokeh

    metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
    fig = mmd_bokeh.make_figure(metrics, title='Near-Surface Temperature')
    mmd_bokeh.add_markersticks(fig, metrics, labels=stnslist, group='Near-Surface Temperature')
    mmd_bokeh.save(fig, 'example_bokeh1.html', title='Multimetric Diagram - Ex 1')
    ```

    <iframe
      src="assets/example_bokeh1.html"
      width="100%"
      height="780"
      style="border:none;"
      loading="lazy">
    </iframe>

## Ex 3: Pattern-Only Diagram

Same as Ex 2, but pattern-only: `patternonly=True` in `calculate_metrics()` and `make_fig_axes()` (or `make_figure()` in Bokeh). Bias is set to zero (MB = 0, and RMSD takes its zero-bias value), so the markers have no sticks; the markerstick keys are omitted and the radial label is `URMSD/SDQ` alone. The other metrics are unchanged, so the markers are where they are in Ex 2. DIAS still includes the bias; to show it, color the markers by it with `add_markersticks(..., color_by='DIAS')` (see Ex 7 for coloring).

=== "Matplotlib"

    ```python
    import multimetricdiagram as mmd

    metrics = [
        mmd.calculate_metrics(mod, obs, patternonly=True)
        for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)
    ]
    fig, ax_polar, ax_legend = mmd.make_fig_axes(metrics, patternonly=True)
    for stn, m in zip(stnslist, metrics):
        mmd.add_markerstick(ax_polar, m, label_info={'text': stn})
    legend_entry = {'label': 'Near-Surface Temperature', 'label_info': {'text': 'StnID'}}
    mmd.add_labeledmarker_legend(ax_legend, legend_entry, loc='center')
    fig.savefig('example3.png', dpi=300)
    ```

    ![Example 3: Pattern-only diagram, markers without bias sticks](assets/example3.png)

=== "Bokeh"

    ```python
    import multimetricdiagram as mmd
    from multimetricdiagram import bokeh as mmd_bokeh

    metrics = [
        mmd.calculate_metrics(mod, obs, patternonly=True)
        for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)
    ]
    fig = mmd_bokeh.make_figure(
        metrics, patternonly=True, title='Near-Surface Temperature (Pattern Only)'
    )
    mmd_bokeh.add_markersticks(fig, metrics, labels=stnslist, group='Near-Surface Temperature')
    mmd_bokeh.save(fig, 'example_bokeh3.html', title='Multimetric Diagram - Ex 3')
    ```

    <iframe
      src="assets/example_bokeh3.html"
      width="100%"
      height="780"
      style="border:none;"
      loading="lazy">
    </iframe>

## Ex 4: Two Labels per Markerstick, Custom Style, Legend on Polar Axes

Same as Ex 2, but: near-bottom temperature; two labels per markerstick; custom markerstick style; legend at lower left on polar axes. The outer ring is kept because one CC is negative (station D04).

=== "Matplotlib"

    ```python
    import multimetricdiagram as mmd

    metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempBottomMod, TempBottomObs)]
    fig, ax_polar, _ = mmd.make_fig_axes(metrics)  # legend axes not used
    style = {'marker': 's', 'color': 'b'}
    for stn, z, m in zip(stnslist, depth, metrics):
        labels = [{'text': stn, 'position': 'beside'}, {'text': z, 'position': 'inside'}]
        mmd.add_markerstick(ax_polar, m, markerstick_style=style, label_info=labels)
    legend_labels = [
        {'text': 'StnID', 'position': 'beside'},
        {'text': 'Depth [m]', 'position': 'inside'},
    ]
    legend_entry = {
        'label': 'Near-Bottom Temperature',
        'markerstick_style': style,
        'label_info': legend_labels,
    }
    # legend inside the diagram: its upper-left corner at (0.02, 0.42), in fractions of ax_polar
    mmd.add_labeledmarker_legend(ax_polar, legend_entry, loc='upper left', bbox_to_anchor=(0.02, 0.42))
    fig.savefig('example4.png', dpi=300)
    ```

    ![Example 4: Near-bottom temperature with two labels per markerstick, custom style, and legend on polar axes](assets/example4.png)

=== "Bokeh"

    ```python
    import multimetricdiagram as mmd
    from multimetricdiagram import bokeh as mmd_bokeh

    metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempBottomMod, TempBottomObs)]
    fig = mmd_bokeh.make_figure(metrics, title='Near-Bottom Temperature')
    mmd_bokeh.add_markersticks(
        fig,
        metrics,
        labels=stnslist,
        group='Near-Bottom Temperature',
        markerstick_style={'marker': 's', 'color': 'b'},
        hover_data={'Depth [m]': depth},
    )
    mmd_bokeh.save(fig, 'example_bokeh4.html', title='Multimetric Diagram - Ex 4')
    ```

    <iframe
      src="assets/example_bokeh4.html"
      width="100%"
      height="780"
      style="border:none;"
      loading="lazy">
    </iframe>

## Ex 5: Two Groups Superposed on One Diagram

Groups of Ex 2 and Ex 4 superposed on one diagram. In Matplotlib, a labeledmarker legend with two items is placed at lower left on the polar axes. In Bokeh, click a legend entry to toggle each group and hover any markerstick to inspect metrics and extra metadata (`Depth [m]`).

=== "Matplotlib"

    ```python
    import multimetricdiagram as mmd

    surface = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
    bottom = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempBottomMod, TempBottomObs)]
    fig, ax_polar, _ = mmd.make_fig_axes(surface + bottom)  # legend axes not used
    style = {'marker': 's', 'color': 'b'}
    for i, stn in enumerate(stnslist):
        mmd.add_markerstick(ax_polar, surface[i], label_info={'text': stn})
        labels = [{'text': stn, 'position': 'beside'}, {'text': depth[i], 'position': 'inside'}]
        mmd.add_markerstick(ax_polar, bottom[i], markerstick_style=style, label_info=labels)
    legend_labels = [
        {'text': 'StnID', 'position': 'beside'},
        {'text': 'Depth [m]', 'position': 'inside'},
    ]
    mmd.add_labeledmarker_legend(
        ax_polar,
        [
            {'label': 'Near-Surface Temperature', 'label_info': {'text': 'StnID'}},
            {
                'label': 'Near-Bottom Temperature',
                'markerstick_style': style,
                'label_info': legend_labels,
            },
        ],
        loc='upper left',
        bbox_to_anchor=(0.02, 0.42),
    )
    fig.savefig('example5.png', dpi=300)
    ```

    ![Example 5: Near-surface and near-bottom temperature superposed on one diagram](assets/example5.png)

=== "Bokeh"

    ```python
    import multimetricdiagram as mmd
    from multimetricdiagram import bokeh as mmd_bokeh

    surface = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
    bottom = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempBottomMod, TempBottomObs)]

    fig = mmd_bokeh.make_figure(surface + bottom, title='Near-Surface and Near-Bottom Temperature')
    mmd_bokeh.add_markersticks(fig, surface, labels=stnslist, group='Near-Surface Temperature')
    mmd_bokeh.add_markersticks(
        fig,
        bottom,
        labels=stnslist,
        group='Near-Bottom Temperature',
        markerstick_style={'marker': 's', 'color': 'b'},
        hover_data={'Depth [m]': depth},
    )
    mmd_bokeh.save(fig, 'example_bokeh5.html', title='Multimetric Diagram - Ex 5')
    ```

    <iframe
      src="assets/example_bokeh5.html"
      width="100%"
      height="780"
      style="border:none;"
      loading="lazy">
    </iframe>

## Ex 6: Vector Inputs & Crowded Markersticks

Vector inputs (near-surface current); six model-observation pairs whose markersticks crowd together. In Matplotlib, labels are repositioned by `adjust_markerstick_labels()` to avoid overlap (with leader lines back to their markers). In Bokeh, scroll-wheel zoom and hover tooltips identify each markerstick directly without clutter. No CC is negative, so the outer ring is omitted.

=== "Matplotlib"

    ```python
    import multimetricdiagram as mmd

    metrics = [
        mmd.calculate_metrics(mod, obs) for mod, obs in zip(CurrentSurfaceMod, CurrentSurfaceObs)
    ]
    fig, ax_polar, _ = mmd.make_fig_axes(metrics)  # legend axes not used
    style = {'marker': '^'}
    results = []
    for stn, m in zip(stnslist, metrics):
        results.append(
            mmd.add_markerstick(ax_polar, m, markerstick_style=style, label_info={'text': stn})
        )
    mmd.adjust_markerstick_labels(ax_polar, results)
    legend_entry = {
        'label': 'Near-Surface Current',
        'markerstick_style': style,
        'label_info': {'text': 'StnID'},
    }
    mmd.add_labeledmarker_legend(ax_polar, legend_entry, loc='upper left', bbox_to_anchor=(0.02, 0.42))
    fig.savefig('example6.png', dpi=300)
    ```

    ![Example 6: Vector inputs with crowded markersticks repositioned by adjust_markerstick_labels()](assets/example6.png)

=== "Bokeh"

    ```python
    import multimetricdiagram as mmd
    from multimetricdiagram import bokeh as mmd_bokeh

    metrics = [
        mmd.calculate_metrics(mod, obs) for mod, obs in zip(CurrentSurfaceMod, CurrentSurfaceObs)
    ]
    fig = mmd_bokeh.make_figure(metrics, title='Near-Surface Current')
    mmd_bokeh.add_markersticks(
        fig,
        metrics,
        labels=stnslist,
        group='Near-Surface Current',
        markerstick_style={'marker': '^', 'color': 'r'},
    )
    mmd_bokeh.save(fig, 'example_bokeh6.html', title='Multimetric Diagram - Ex 6')
    ```

    <iframe
      src="assets/example_bokeh6.html"
      width="100%"
      height="780"
      style="border:none;"
      loading="lazy">
    </iframe>

## Ex 7: Color Markersticks by an Additional Variable

Color markersticks by an additional variable (here, station bottom depth) using `add_markersticks()` with `color_by`, the default colormap (`'brightovergray'`), `vmin`/`vmax` (or a shared `make_colormap()` in Bokeh), and a horizontal colorbar across two groups (near-surface circles, near-bottom squares). Legend entries use neutral dark gray so marker shape encodes group and color encodes depth.

=== "Matplotlib"

    ```python
    import multimetricdiagram as mmd

    surface = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
    bottom = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempBottomMod, TempBottomObs)]
    fig, ax_polar, ax_legend = mmd.make_fig_axes(surface + bottom)

    vmin, vmax = min(depth), max(depth)
    res_surf = mmd.add_markersticks(
        ax_polar,
        surface,
        label_info=stnslist,
        markerstick_style={'marker': 'o'},
        color_by=depth,
        color_label='Depth [m]',
        vmin=vmin,
        vmax=vmax,
    )
    res_bot = mmd.add_markersticks(
        ax_polar,
        bottom,
        label_info=stnslist,
        markerstick_style={'marker': 's'},
        color_by=depth,
        vmin=vmin,
        vmax=vmax,
        colorbar=False,
    )
    mmd.adjust_markerstick_labels(ax_polar, [res_surf, res_bot])
    mmd.add_labeledmarker_legend(
        ax_legend,
        [
            {
                'label': 'Near-Surface Temperature',
                'markerstick_style': {'marker': 'o', 'color': '0.3'},
                'label_info': {'text': 'StnID'},
            },
            {
                'label': 'Near-Bottom Temperature',
                'markerstick_style': {'marker': 's', 'color': '0.3'},
                'label_info': {'text': 'StnID'},
            },
        ],
        loc='center',
    )
    fig.savefig('example7.png', dpi=300)
    ```

    ![Example 7: Markersticks colored by station bottom depth with a shared colorbar](assets/example7.png)

=== "Bokeh"

    ```python
    import multimetricdiagram as mmd
    from multimetricdiagram import bokeh as mmd_bokeh

    surface = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
    bottom = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempBottomMod, TempBottomObs)]

    fig = mmd_bokeh.make_figure(surface + bottom, title='Temperature Colored by Station Depth')
    cmap = mmd_bokeh.make_colormap(min(depth), max(depth), label='Depth [m]')
    mmd_bokeh.add_markersticks(
        fig,
        surface,
        labels=stnslist,
        group='Near-Surface Temperature',
        markerstick_style={'marker': 'o'},
        color_by=depth,
        colormap=cmap,
    )
    mmd_bokeh.add_markersticks(
        fig,
        bottom,
        labels=stnslist,
        group='Near-Bottom Temperature',
        markerstick_style={'marker': 's'},
        color_by=depth,
        colormap=cmap,
    )
    mmd_bokeh.save(fig, 'example_bokeh7.html', title='Multimetric Diagram - Ex 7')
    ```

    <iframe
      src="assets/example_bokeh7.html"
      width="100%"
      height="840"
      style="border:none;"
      loading="lazy">
    </iframe>

## Ex 8: Taylor Diagram

Same as Ex 2, but on a Taylor diagram (`multimetricdiagram.alt.taylor` for Matplotlib, `multimetricdiagram.bokeh.alt.taylor` for Bokeh). No CC is negative, so the left quadrant is omitted. `make_fig_axes()` / `make_figure()` also uses the metrics to choose the outer radius. Two example figures: `patternonly=True`, bias set to zero, only markers with no bias sticks (`example8_patternonly.png` / `example_bokeh8_patternonly.html`); then default (`patternonly=False`) so bias sticks are shown (`example8.png` / `example_bokeh8.html`). In the latter, note the stations appear in different order, by distance of stick end to star, compared to Ex 2; the ordering is by NSE here and by DIAS in Ex 2. The `patternonly=True` figure is the Taylor diagram counterpart of Ex 3.

=== "Matplotlib"

    ```python
    import multimetricdiagram as mmd

    taylor = mmd.alt.taylor
    for patternonly in (True, False):
        metrics = [
            taylor.calculate_metrics(mod, obs, patternonly=patternonly)
            for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)
        ]
        fig, ax_polar, ax_legend = taylor.make_fig_axes(metrics, patternonly=patternonly)
        for stn, m in zip(stnslist, metrics):
            taylor.add_markerstick(ax_polar, m, label_info={'text': stn})
        legend_entry = {'label': 'Near-Surface Temperature', 'label_info': {'text': 'StnID'}}
        taylor.add_labeledmarker_legend(ax_legend, legend_entry, loc='center')
        fig.savefig('example8_patternonly.png' if patternonly else 'example8.png', dpi=300)
    ```

    **`patternonly=True`** (markers only, no bias sticks):

    ![Example 8 (patternonly=True): Taylor diagram without bias sticks](assets/example8_patternonly.png)

    **`patternonly=False`** (default, with bias sticks):

    ![Example 8 (patternonly=False): Taylor diagram with bias sticks](assets/example8.png)

=== "Bokeh"

    ```python
    from multimetricdiagram.bokeh.alt import taylor

    for patternonly in (True, False):
        metrics = [
            taylor.calculate_metrics(mod, obs, patternonly=patternonly)
            for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)
        ]
        title = 'Taylor Diagram — Pattern Only' if patternonly else 'Taylor Diagram — With Bias Sticks'
        fig = taylor.make_figure(metrics, patternonly=patternonly, title=title)
        taylor.add_markersticks(fig, metrics, labels=stnslist, group='Near-Surface Temperature')
        out = 'example_bokeh8_patternonly.html' if patternonly else 'example_bokeh8.html'
        taylor.save(fig, out, title=title)
    ```

    **`patternonly=True`** (markers only, no bias sticks):

    <iframe
      src="assets/example_bokeh8_patternonly.html"
      width="100%"
      height="740"
      style="border:none;"
      loading="lazy">
    </iframe>

    **`patternonly=False`** (default, with bias sticks):

    <iframe
      src="assets/example_bokeh8.html"
      width="100%"
      height="740"
      style="border:none;"
      loading="lazy">
    </iframe>
