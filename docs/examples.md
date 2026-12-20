# Usage Examples

!!! tip "DPI"
    Save figures at `dpi=300` or more for clear images (the layout does not depend on `dpi`; matplotlib's default is 100 dpi).

The examples use these lists, one entry per station: `stnslist` (station names), `depth` (bottom depths), `TempSurfaceMod`/`TempSurfaceObs` and `TempBottomMod`/`TempBottomObs` (temperature time series, arrays of shape `(n,)`), and `CurrentSurfaceMod`/`CurrentSurfaceObs` (velocity time series, arrays of shape `(n, 2)`). Runnable versions are in the `usage_examples` folder: `example1.py` to `example8.py`, with synthetic data from `example_data.py`. Run them from that folder, e.g. `python example1.py`; each saves its plot there (`example1.png`, ...).

In every example the metrics are computed first, then passed to `make_fig_axes()`. In Ex 1 to 7 it uses them to omit the diagram's outer ring (CC < 0) when no CC is negative, which leaves more room for the markersticks. In Ex 8 it uses them in the same way for the Taylor diagram's left quadrant (CC < 0).

## Ex 1: Single Group, Default Style

One group of model-observation pairs; default marker style, no marker labels; legend in the legend axes above the diagram; legend by Matplotlib's built-in `ax.legend()`, simpler and more direct than `add_labeledmarker_legend()` because no marker labels are needed. No CC is negative, so the outer ring is omitted.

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

## Ex 2: One Label per Markerstick & Labeled-Marker Legend

Same as Ex 1, but: one label per markerstick; labeledmarker legend.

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

## Ex 3: Pattern-Only Diagram

Same as Ex 2, but pattern-only: `patternonly=True` in `calculate_metrics()` and `make_fig_axes()`. Bias is set to zero (MB = 0, and RMSD takes its zero-bias value), so the markers have no sticks; the markerstick keys are omitted and the radial label is `URMSD/SDQ` alone. The other metrics are unchanged, so the markers are where they are in Ex 2. DIAS still includes the bias; to show it, color the markers by it with `add_markersticks(..., color_by='DIAS')` (see Ex 7 for coloring).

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

## Ex 4: Two Labels per Markerstick, Custom Style, Legend on Polar Axes

Same as Ex 2, but: near-bottom temperature; two labels per markerstick; custom markerstick style; legend at lower left on polar axes. The outer ring is kept because one CC is negative (station D04).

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

## Ex 5: Two Groups Superposed on One Diagram

Groups of Ex 2 and Ex 4 superposed on one diagram; labeledmarker legend with two items (one `add_labeledmarker_legend()` call, 2-item list passed); legend at lower left on polar axes.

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

## Ex 6: Vector Inputs & Crowded Markersticks

Vector inputs (near-surface current); six model-observation pairs whose markersticks crowd together, labels repositioned by `adjust_markerstick_labels()` to avoid overlap (with leader lines back to their markers). No CC is negative, so the outer ring is omitted.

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

## Ex 7: Color Markersticks by an Additional Variable

Color markersticks by an additional variable (here, station bottom depth) using `add_markersticks()` with `color_by`, the default colormap (`'brightovergray'`), `vmin`/`vmax`, and a horizontal colorbar across two groups (near-surface circles, near-bottom squares). Legend entries use neutral dark gray so marker shape encodes group and color encodes depth.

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

## Ex 8: Taylor Diagram

Same as Ex 2, but on a Taylor diagram (`multimetricdiagram.alt.taylor`). No CC is negative, so the left quadrant is omitted. `make_fig_axes()` also uses the metrics to choose the outer radius. Two example figures: `patternonly=True`, bias set to zero, only markers with no bias sticks (`example8_patternonly.png`); then default (`patternonly=False`) so bias sticks are shown (`example8.png`). In the latter, note the stations appear in different order, by distance of stick end to star, compared to Ex 2; the ordering is by NSE here and by DIAS in Ex 2. The `patternonly=True` figure is the Taylor diagram counterpart of Ex 3.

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
