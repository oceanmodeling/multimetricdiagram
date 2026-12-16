# Ex 8 (Bokeh): Taylor diagram (multimetricdiagram.bokeh.alt.taylor), patternonly=True
# (markers only) and default patternonly=False (with bias sticks). No CC is negative, so the
# left quadrant is omitted.

"""Bokeh version of Ex 8 of the documentation usage examples, with synthetic data."""

from example_data import TempSurfaceMod, TempSurfaceObs, stnslist

from multimetricdiagram.bokeh.alt import taylor

for patternonly in (True, False):
    metrics = [
        taylor.calculate_metrics(mod, obs, patternonly=patternonly)
        for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)
    ]
    title = (
        'Taylor Diagram — Pattern Only' if patternonly else 'Taylor Diagram — With Bias Sticks'
    )
    fig = taylor.make_figure(metrics, patternonly=patternonly, title=title)
    taylor.add_markersticks(fig, metrics, labels=stnslist, group='Near-Surface Temperature')
    out = 'example_bokeh8_patternonly.html' if patternonly else 'example_bokeh8.html'
    taylor.save(fig, out, title=title)
