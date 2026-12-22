# Ex 3 (Bokeh): Pattern-only multimetric diagram (patternonly=True): markers without bias
# sticks, markerstick keys omitted, radial label 'URMSD/SDQ'. No CC is negative, so the
# outer ring is omitted.

"""Bokeh version of Ex 3 of the documentation usage examples, with synthetic data."""

from example_data import TempSurfaceMod, TempSurfaceObs, stnslist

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
