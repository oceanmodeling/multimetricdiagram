# Ex 3: Same as Ex 2, but pattern-only: patternonly=True in calculate_metrics() and
# make_fig_axes(), so bias is set to zero and the markers have no sticks; the markerstick keys
# are omitted and the radial label is URMSD/SDQ alone. Marker positions are the same as in Ex 2.

"""Ex 3 of the documentation usage examples, with synthetic data (example_data.py)."""

from example_data import TempSurfaceMod, TempSurfaceObs, stnslist

import multimetricdiagram as mmd

metrics = [mmd.calculate_metrics(mod, obs, patternonly=True)
           for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
fig, ax_polar, ax_legend = mmd.make_fig_axes(metrics, patternonly=True)
for stn, m in zip(stnslist, metrics):
    mmd.add_markerstick(ax_polar, m, label_info={'text': stn})
legend_entry = {'label': 'Near-Surface Temperature', 'label_info': {'text': 'StnID'}}
mmd.add_labeledmarker_legend(ax_legend, legend_entry, loc='center')
fig.savefig('example3.png', dpi=300)
