# Ex 7 (Bokeh): Color markersticks by an additional variable (station bottom depth) with the
# default 'brightovergray' palette and a shared horizontal colorbar across two groups
# (near-surface circles, near-bottom squares).

"""Bokeh version of Ex 7 of the documentation usage examples, with synthetic data."""

from example_data import (
    TempBottomMod,
    TempBottomObs,
    TempSurfaceMod,
    TempSurfaceObs,
    depth,
    stnslist,
)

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
