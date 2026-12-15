# Ex 1: One group of model-observation pairs; default marker style, no marker labels; legend in
# the legend axes above the diagram; legend by Matplotlib's built-in ax.legend(), simpler and
# more direct than add_labeledmarker_legend() because no marker labels are needed. No CC is
# negative, so the CC < 0 ring is omitted.

"""Ex 1 of the documentation usage examples, with synthetic data (example_data.py)."""

from example_data import TempSurfaceMod, TempSurfaceObs

import multimetricdiagram as mmd

metrics = [mmd.calculate_metrics(mod, obs) for mod, obs in zip(TempSurfaceMod, TempSurfaceObs)]
fig, ax_polar, ax_legend = mmd.make_fig_axes(metrics)
for m in metrics:
    ms = mmd.add_markerstick(ax_polar, m)
ax_legend.legend([ms.marker], ['Near-Surface Temperature'], loc='center')
fig.savefig('example1.png', dpi=300)
