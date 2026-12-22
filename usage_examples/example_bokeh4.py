# Ex 4 (Bokeh): Near-bottom temperature with custom markerstick style and extra hover metadata
# (Depth [m]). The outer ring is kept because one CC is negative (station D04).

"""Bokeh version of Ex 4 of the documentation usage examples, with synthetic data."""

from example_data import TempBottomMod, TempBottomObs, depth, stnslist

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
