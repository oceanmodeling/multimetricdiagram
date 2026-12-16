# Ex 1 (Bokeh): Single group of model-observation pairs, default style. No CC is negative,
# so the outer ring is omitted.

"""Bokeh version of Ex 1 of the documentation usage examples, with synthetic data."""

from example_data import TempSurfaceMod, TempSurfaceObs, stnslist

import multimetricdiagram as mmd
from multimetricdiagram import bokeh as mmd_bokeh

metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
fig = mmd_bokeh.make_figure(metrics, title='Near-Surface Temperature')
mmd_bokeh.add_markersticks(fig, metrics, labels=stnslist, group='Near-Surface Temperature')
mmd_bokeh.save(fig, 'example_bokeh1.html', title='Multimetric Diagram - Ex 1')
