# Python API

This page documents the **public Python API** of `multimetricdiagram`, including the core metric calculations, diagram plotting functions, and the Taylor diagram module (`multimetricdiagram.alt.taylor`).

---

## Metrics

Compute scalar, 2-D vector, or circular model-observation comparison metrics.

::: multimetricdiagram.calculate_metrics

---

## Multimetric Diagram

Static, publication-ready polar multimetric diagrams.

::: multimetricdiagram.make_fig_axes
::: multimetricdiagram.add_markerstick
::: multimetricdiagram.add_markersticks
::: multimetricdiagram.markerstick.MarkerStick
::: multimetricdiagram.markerstick.MarkerSticks
::: multimetricdiagram.adjust_markerstick_labels
::: multimetricdiagram.add_labeledmarker_legend
::: multimetricdiagram.text_polar

---

## Taylor Diagram

Taylor diagram with the multimetric diagram's markersticks, labels, and legend (`multimetricdiagram.alt.taylor`).

::: multimetricdiagram.alt.taylor.calculate_metrics
::: multimetricdiagram.alt.taylor.make_fig_axes
::: multimetricdiagram.alt.taylor.add_markerstick
::: multimetricdiagram.alt.taylor.add_markersticks

---

## Interactive Bokeh Backend

Optional interactive HTML plots (`pip install multimetricdiagram[bokeh]`), loaded only when `multimetricdiagram.bokeh` is imported.

### Multimetric Diagram (`multimetricdiagram.bokeh`)

::: multimetricdiagram.bokeh.make_figure
::: multimetricdiagram.bokeh.add_markersticks
::: multimetricdiagram.bokeh.add_markerstick
::: multimetricdiagram.bokeh.make_colormap
::: multimetricdiagram.bokeh.save
::: multimetricdiagram.bokeh.get_polar_figure

### Taylor Diagram (`multimetricdiagram.bokeh.alt.taylor`)

::: multimetricdiagram.bokeh.alt.taylor.make_figure
::: multimetricdiagram.bokeh.alt.taylor.add_markersticks
::: multimetricdiagram.bokeh.alt.taylor.add_markerstick
