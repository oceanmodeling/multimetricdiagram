![multimetricdiagram logo](logo.png)

# multimetricdiagram

This package enables creation of **multimetric diagrams** — polar plots to visualize quantified differences/similarities of paired model and observation scalar or vector arrays (e.g., an array of scalar or vector model values and an array of associated observations; can be time series, spatial data, or any index).

For each pair, a single **markerstick** on the plot conveys five metrics:

- **Total difference**: root mean square difference (`RMSD`) normalized by the model and observation standard deviations in quadrature (`SDQ`).
- **Bias component**: normalized mean bias (`MB/SDQ`).
- **Pattern component**: unbiased RMSD normalized by SDQ (`URMSD/SDQ`), decomposed into:
    - **Amplitude contribution**: strength of variability, as measured by the standard deviation or variance (`MSD/OSD`, `VS`).
    - **Phase contribution**: degree to which model and observations vary together, as measured by the correlation coefficient (`CC`).

*(Amplitude and phase are used here, for convenience, in the broad sense that does not assume periodic signals.)*

### Key properties

- **DIAS ordering**: markerstick tip-ends are ordered by `RMSD/SDQ` and hence by their values of the **Diagnostic Index of Agreement with Symmetry (DIAS)**. See the [presentation slides](assets/Codiga_2026-12-01_NOAACstlMdlgSciSem.pdf).
- **General applicability**: framed here in terms of model-observation pairs, but equally applicable to model-model comparisons or evaluations of paired observations collected by different measurement methods.
- **Comparison with a Taylor diagram**: similar to a normalized Taylor diagram that includes bias sticks, with two main exceptions:
    1. The perfection star is co-located with the polar plot origin.
    2. Model-observation comparisons — indicated by the distance between stick-ends of the markersticks and the perfection star — are ordered by **DIAS** (not Nash-Sutcliffe efficiency, NSE) and therefore **reward realistic variance** (unlike NSE's reward for damped variance).

## At a Glance

See [Usage Examples](examples.md) for the full set of examples and [Diagram Elements](diagram-elements.md) for definitions.

![Multimetric diagram showing near-surface and near-bottom temperature comparisons](assets/example4.png)

## Installation

!!! note "These pages describe the upcoming version 0.3.0"
    Version 0.2.0, the current release, does not have `add_markersticks()`, so Ex 6 in the usage examples will not run with it. The other examples run as shown. To use `add_markersticks()` now, install the development version:

    ```bash
    pip uninstall multimetricdiagram
    pip install git+https://github.com/oceanmodeling/multimetricdiagram.git
    ```

Requires Python 3.11 or later. Dependencies: `numpy` 1.26 or later, `matplotlib` 3.8 or later.

=== "PyPI"

    ```bash
    pip install multimetricdiagram
    ```

=== "Conda / Mamba"

    ```bash
    mamba install -c conda-forge multimetricdiagram
    ```

=== "From source (local, editable)"

    From the repository root folder:

    ```bash
    pip install -e .
    ```

    With conda: install the dependencies from conda-forge, then the package without dependencies:

    ```bash
    conda install -c conda-forge numpy matplotlib
    pip install --no-deps -e .
    ```

The usage examples assume the package is imported as:

```python
import multimetricdiagram as mmd
```

## Acknowledgments

Label placement in `adjust_markerstick_labels()` was originally built on [textalloc](https://github.com/ckjellson/textalloc) by Christoffer Kjellson.

## License

BSD 3-Clause License. See [`LICENSE`](https://github.com/oceanmodeling/multimetricdiagram/blob/main/LICENSE).

## Citation

If you use this package, please cite:

> Codiga, Daniel L., "Improved Evaluation and Communication of Model–Observation Comparisons: The Diagnostic Index of Agreement with Symmetry, and the Multimetric Diagram as an Alternative to the Taylor Diagram", submitted manuscript, 2026.

Presentation slides: Codiga, Daniel L., "Improved Model-Observation Comparisons: the Diagnostic Index of Agreement with Symmetry, and the Multimetric Diagram as an Alternative to the Taylor Diagram", NOAA Coastal Ocean Modeling Science Seminar, December 1, 2026. [Slides (PDF, 5 MB)](assets/Codiga_2026-12-01_NOAACstlMdlgSciSem.pdf)

The manuscript citation is in [`CITATION.cff`](https://github.com/oceanmodeling/multimetricdiagram/blob/main/CITATION.cff), from which GitHub's "Cite this repository" button gives it in APA and BibTeX formats.

*D. Codiga, with Claude agents, 11/2026*
