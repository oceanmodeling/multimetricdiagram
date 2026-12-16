# Ex 7: Color markersticks by an additional variable (station bottom depth) with a shared
# colormap and horizontal colorbar across two groups (near-surface circles, near-bottom squares),
# using add_markersticks(). Legend icons use neutral dark gray so shape encodes group and color
# encodes depth.

"""Ex 7 of the documentation usage examples, with synthetic data (example_data.py)."""

from example_data import (
    TempBottomMod,
    TempBottomObs,
    TempSurfaceMod,
    TempSurfaceObs,
    depth,
    stnslist,
)

import multimetricdiagram as mmd

surface = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
bottom = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempBottomMod, TempBottomObs)]
fig, ax_polar, ax_legend = mmd.make_fig_axes(surface + bottom)

vmin, vmax = min(depth), max(depth)
res_surf = mmd.add_markersticks(
    ax_polar, surface, label_info=stnslist,
    markerstick_style={'marker': 'o', 'alpha': 0.85},
    color_by=depth, color_label='Depth [m]', cmap='turbo', vmin=vmin, vmax=vmax,
)
res_bot = mmd.add_markersticks(
    ax_polar, bottom, label_info=stnslist,
    markerstick_style={'marker': 's', 'alpha': 0.85},
    color_by=depth, cmap='turbo', vmin=vmin, vmax=vmax, colorbar=False,
)
mmd.adjust_markerstick_labels(ax_polar, [res_surf, res_bot])
mmd.add_labeledmarker_legend(ax_legend, [
    {'label': 'Near-Surface Temperature',
     'markerstick_style': {'marker': 'o', 'color': '0.3'},
     'label_info': {'text': 'StnID'}},
    {'label': 'Near-Bottom Temperature',
     'markerstick_style': {'marker': 's', 'color': '0.3'},
     'label_info': {'text': 'StnID'}},
], loc='center')
fig.savefig('example7.png', dpi=300)
