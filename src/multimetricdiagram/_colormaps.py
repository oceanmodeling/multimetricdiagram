"""Colormaps for color_by: no pale colors, so thin lines stay legible on the gray shading."""

from matplotlib import colormaps
from matplotlib.colors import Colormap, LinearSegmentedColormap

_COLORS = {
    # violet, purple, blue, green, ochre, orange, red (default)
    'brightovergray': (
        '#a21fd0 #8c20cb #7421c6 #5d22c1 #4930c9 #2f46d7 #135de6 #0f6ac4 #0d72a8 '
        '#0d7796 #0c7c84 #0b8076 #0b8564 #0a8a4f #198a2d #3d8800 #638200 #7c7e00 '
        '#967b00 #af7700 #c97300 #e06d01 #de5604 #dc3b09 #d81010'
    ),
    # dark blue, violet, orange; steadily lighter, so it also works in grayscale
    'brightovergray_colorblindfriendlier': (
        '#10107a #36229e #5b33c1 #793ebe #8f45a3 #a34a8c #b95171 #d35853 #f06030'
    ),
}
COLORMAPS = {
    name: LinearSegmentedColormap.from_list(name, colors.split())
    for name, colors in _COLORS.items()
}


def resolve_cmap(cmap: str | Colormap) -> Colormap:
    """Resolve a built-in, matplotlib, or optional colorcet colormap name, or a Colormap."""
    if isinstance(cmap, Colormap):
        return cmap
    if cmap in COLORMAPS:
        return COLORMAPS[cmap]
    if cmap.endswith('_r') and cmap[:-2] in COLORMAPS:
        return COLORMAPS[cmap[:-2]].reversed()
    if cmap in colormaps:
        return colormaps[cmap]
    try:
        import colorcet as cc  # pylint: disable=import-error,import-outside-toplevel
    except ImportError as exc:
        raise KeyError(
            f'{cmap!r} is not a known colormap name (install colorcet to use colorcet names)'
        ) from exc
    if cmap in cc.cm:
        return cc.cm[cmap]
    return colormaps[cmap]  # importing colorcet also registers 'cet_*' names with matplotlib
