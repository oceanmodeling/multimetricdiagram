# Ex 6 (Bokeh): Vector inputs (near-surface current) with crowded markersticks. Interactive
# zoom and hover tooltips identify each markerstick without static label placement. No CC is
# negative, so the outer ring is omitted.

"""Bokeh version of Ex 6 of the documentation usage examples, with synthetic data."""

from example_data import CurrentSurfaceMod, CurrentSurfaceObs, stnslist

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
