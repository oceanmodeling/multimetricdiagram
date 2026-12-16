# Ex 5 (Bokeh): Two groups superposed on one diagram (near-surface and near-bottom
# temperature), with click-to-hide legend and extra hover metadata (Depth [m]). The outer
# ring is kept because one near-bottom station has CC < 0.

"""Bokeh version of Ex 5 of the documentation usage examples, with synthetic data."""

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
