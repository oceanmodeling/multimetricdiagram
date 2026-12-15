# Ex 2: Same as Ex 1, but: one label per markerstick; labeledmarker legend.

"""Ex 2 of the documentation usage examples, with synthetic data (example_data.py)."""

from example_data import TempSurfaceMod, TempSurfaceObs, stnslist

import multimetricdiagram as mmd

metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
fig, ax_polar, ax_legend = mmd.make_fig_axes(metrics)
for stn, m in zip(stnslist, metrics):
    mmd.add_markerstick(ax_polar, m, label_info={'text': stn})
legend_entry = {'label': 'Near-Surface Temperature', 'label_info': {'text': 'StnID'}}
mmd.add_labeledmarker_legend(ax_legend, legend_entry, loc='center')
fig.savefig('example2.png', dpi=300)
