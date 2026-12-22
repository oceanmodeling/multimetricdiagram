"""Backend-agnostic geometry, validation and color-mapping helpers."""

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any, NamedTuple

import numpy as np

R_MAX = float(np.sqrt(2.0))
R_MAX_BY_OUTER_RING: dict[bool, float] = {False: 1.0, True: R_MAX}
THETA_MIN_DEG = -45.0
THETA_MAX_DEG = 225.0

# |1 - r²| (= VS*CC) below this counts as r = 1: the marker is on the unit circle (CC = 0)
RING_TOL = 1e-12

REQUIRED_METRICS = frozenset(
    {
        'RMSDonSDQ',
        'URMSDonSDQ',
        'MBonSDQ',
        'CC',
        'VS',
        'MSD',
        'OSD',
        'n',
        'ddof',
    }
)

TAYLOR_REQUIRED_METRICS = frozenset(
    {
        'MSD',
        'OSD',
        'CC',
        'RMSD',
        'URMSD',
        'MB',
        'n',
        'ddof',
        'MSDonOSD',
        'RMSDonOSD',
        'URMSDonOSD',
        'MBonOSD',
    }
)

_NICE_STEPS = (1.0, 2.0, 2.5, 5.0, 10.0)

DEFAULT_VD_STEPS = np.linspace(0.0, 1.0, 11) ** 2
DEFAULT_VD_GRAY_MIN = 0.5
DEFAULT_VD_GRAY_MAX = 0.95
DEFAULT_CC_POS = np.arange(0.1, 1.0, 0.1)
DEFAULT_CC_NEG = np.arange(-0.9, 0.0, 0.1)


class MarkerStickGeometry(NamedTuple):
    """Polar and Cartesian markerstick coordinates derived from a metrics dict."""

    theta: float
    r: float
    theta_end: float
    r_end: float
    x0: float
    y0: float
    x1: float
    y1: float
    rotation_deg: float
    mb_negative: bool


def _resolve_cc_extension(flag: Any, metrics: Any, param_name: str) -> bool:
    """Resolve outer_ring / left_quadrant (None, True or False) after validating metrics."""
    if not isinstance(metrics, (list, tuple)) or any(
        not isinstance(m, dict) or 'CC' not in m for m in metrics
    ):
        raise ValueError(
            "metrics must be a list or tuple of calculate_metrics() dicts (with 'CC'); "
            "use [] for a blank diagram"
        )
    if flag is None:
        return not metrics or any(m['CC'] < -RING_TOL for m in metrics)
    # check the type, not the value: 1 == True and 0 == False
    if not isinstance(flag, (bool, np.bool_)):
        raise ValueError(  # noqa: TRY004 (ValueError is documented and tested)
            f"{param_name} must be None (automatic), True or False, got {flag!r}"
        )
    return bool(flag)


def resolve_outer_ring(outer_ring: Any, metrics: Any) -> bool:
    """Whether to draw the multimetric diagram's outer ring (CC < 0)."""
    return _resolve_cc_extension(outer_ring, metrics, "outer_ring")


def resolve_left_quadrant(left_quadrant: Any, metrics: Any) -> bool:
    """Whether to draw the Taylor diagram's left quadrant (CC < 0)."""
    return _resolve_cc_extension(left_quadrant, metrics, "left_quadrant")


def check_patternonly_flag(patternonly: Any) -> None:
    """Raise TypeError unless patternonly is a bool (or numpy bool)."""
    if not isinstance(patternonly, (bool, np.bool_)):
        raise TypeError(f"patternonly must be a bool, got {patternonly!r}")


def check_patternonly_markerstick(mb: float, patternonly: bool, make_fn_name: str) -> None:
    """For a markerstick on a pattern-only diagram: its MB (or MB/OSD, MB/SDQ) must be 0."""
    if patternonly and mb != 0:
        raise ValueError(
            f"the diagram is pattern-only ({make_fn_name}(patternonly=True)) but metrics has "
            "MB != 0; compute them with calculate_metrics(..., patternonly=True)"
        )


def check_patternonly_metrics(metrics: Sequence[Mapping[str, Any]]) -> None:
    """For patternonly=True: every metrics dict must have zero bias (MB/OSD = 0, or MB = 0)."""
    biased = [i for i, m in enumerate(metrics) if m.get('MBonOSD', m.get('MB', 0)) != 0]
    if biased:
        raise ValueError(
            f"patternonly=True needs zero-bias metrics, but metrics[{biased[0]}] has MB != 0; "
            "compute them with calculate_metrics(..., patternonly=True)"
        )


def check_positive(name: str, value: Any) -> None:
    """Validate that value is a finite real number > 0 (rejecting bool)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")


def _nice_step(span: float, max_bins: int = 6) -> float:
    raw_step = span / max_bins
    mag = 10.0 ** np.floor(np.log10(raw_step))
    for mult in _NICE_STEPS:
        if mult * mag >= raw_step * (1.0 - 1e-9):
            return float(mult * mag)
    return float(10.0 * mag)


def nice_radius_ticks(r_max: float, max_bins: int = 6) -> np.ndarray:
    """Evenly spaced round radii from 0 up to r_max (steps 1, 2, 2.5, 5, 10)."""
    step = _nice_step(r_max, max_bins=max_bins)
    n_steps = int(np.floor(r_max / step + 1e-9))
    ticks = step * np.arange(0, n_steps + 1)
    return np.round(ticks, 12)


def auto_taylor_r_max(
    metrics: Sequence[Mapping[str, Any]], normalized: bool, star_r: float
) -> float:
    """First round radius tick at or above max(1.5 * star_r, 1.05 * max(MSD/OSD or MSD))."""
    key = 'MSDonOSD' if normalized else 'MSD'
    if not all(key in m for m in metrics):
        raise ValueError(
            f"metrics must be calculate_metrics() dicts (with {key!r}) to choose r_max"
        )
    target = max(1.5 * star_r, 1.05 * max(float(m[key]) for m in metrics))
    step = _nice_step(target, max_bins=6)
    n_steps = int(np.ceil(target / step - 1e-9))
    return float(f"{n_steps * step:.12g}")


def resolve_taylor_scale(
    normalized: Any,
    units: Any,
    osd: Any,
    r_max: Any,
    metrics: Sequence[Mapping[str, Any]],
) -> tuple[float, float]:
    """Validate Taylor scale options and return (star_r, r_max)."""
    if not isinstance(normalized, (bool, np.bool_)):
        raise ValueError(  # noqa: TRY004 (ValueError is documented and tested)
            f"normalized must be True or False, got {normalized!r}"
        )
    if normalized:
        given = [name for name, value in (("units", units), ("osd", osd)) if value is not None]
        if given:
            raise ValueError(
                f"{' and '.join(given)} apply only with normalized=False "
                "(normalized radii are in units of OSD)"
            )
        star_r = 1.0
    else:
        missing = [name for name, value in (("units", units), ("osd", osd)) if value is None]
        if r_max is None and not metrics:
            missing.append("r_max (or non-empty metrics, to choose it)")
        if missing:
            raise ValueError(f"normalized=False needs {', '.join(missing)}")
        if not isinstance(units, str):
            raise ValueError(f"units must be a str, got {units!r}")
        check_positive("osd", osd)
        star_r = float(osd)
    if r_max is None:
        r_max = auto_taylor_r_max(metrics, bool(normalized), star_r) if metrics else 1.5
    check_positive("r_max", r_max)
    if not r_max > star_r:
        raise ValueError(f"r_max={r_max!r} must be beyond the star (radius {star_r!r})")
    return star_r, float(r_max)


def validate_metrics(metrics: Mapping[str, Any]) -> None:
    """Validate that a metrics dict has required keys, valid ddof and consistent identities."""
    missing = REQUIRED_METRICS - set(metrics.keys())
    if missing:
        raise ValueError(f'Missing metrics: {set(missing)}')
    if metrics['ddof'] not in (0, 1):
        raise ValueError(f"metrics['ddof'] must be 0 or 1, got {metrics['ddof']!r}")
    f = metrics['n'] / (metrics['n'] - metrics['ddof'])
    consistency_pairs = (
        (metrics['RMSDonSDQ'] ** 2, metrics['URMSDonSDQ'] ** 2 / f + metrics['MBonSDQ'] ** 2),
        (metrics['URMSDonSDQ'] ** 2, 1 - metrics['VS'] * metrics['CC']),
        (
            metrics['VS'],
            2 * metrics['MSD'] * metrics['OSD'] / (metrics['MSD'] ** 2 + metrics['OSD'] ** 2),
        ),
    )
    if any(not np.isclose(a, b) for a, b in consistency_pairs):
        raise ValueError(
            'Inconsistent metrics: must satisfy (RMSD/SDQ)² = (URMSD/SDQ)²/f + (MB/SDQ)² '
            '(f = n/(n-ddof)), (URMSD/SDQ)² = 1 - VS*CC, and VS = 2*MSD*OSD/(MSD² + OSD²)'
        )


def markerstick_geometry(
    metrics: Mapping[str, Any],
    *,
    outer_ring: bool | None = None,
    patternonly: bool = False,
    validate: bool = True,
    make_fn_name: str = 'make_fig_axes',
) -> MarkerStickGeometry:
    """Compute multimetric diagram marker and stick-tip geometry."""
    if validate:
        validate_metrics(metrics)
    check_patternonly_markerstick(metrics['MBonSDQ'], patternonly, make_fn_name)

    # marker position: r = URMSD/SDQ; theta from CC, or from VS on the unit circle (r ~ 1)
    r = float(metrics['URMSDonSDQ'])
    if np.isclose(r, 0.0):
        theta_deg = 90.0
    elif abs(1 - r * r) < RING_TOL:
        theta_deg = -45.0 + 135.0 * float(metrics['VS'])
    elif r < 1:
        theta_deg = -45.0 + 135.0 * float(np.log(metrics['CC']) / np.log(1 - r * r))
    elif r < R_MAX:
        theta_deg = -45.0 + 135.0 * float(np.log(-metrics['CC']) / np.log(r * r - 1))
    else:
        theta_deg = 90.0
    if not np.isfinite(theta_deg):
        raise ValueError(
            f"marker angle is not finite: CC={metrics['CC']!r} is inconsistent with "
            f'URMSD/SDQ={r!r} (CC must be > 0 where URMSD/SDQ < 1, and < 0 where > 1)'
        )
    if outer_ring is False and r * r - 1 >= RING_TOL:
        raise ValueError(
            f"CC={metrics['CC']!r} < 0 is outside a diagram without the outer ring; pass the "
            f"metrics for all markersticks to {make_fn_name}(), or use "
            f"{make_fn_name}(..., outer_ring=True)"
        )
    if metrics['MSD'] < metrics['OSD']:  # mirror into the left half
        theta_deg = 225.0 - (theta_deg + 45.0)
    theta = float(np.deg2rad(theta_deg))
    # stick: tangent to the circle at the marker, length |MB/SDQ|, clockwise if MB/SDQ > 0
    x0 = float(r * np.cos(theta))
    y0 = float(r * np.sin(theta))
    tx = float(-np.sin(theta))
    ty = float(np.cos(theta))
    stick_len = -float(metrics['MBonSDQ'])
    x1 = x0 + stick_len * tx
    y1 = y0 + stick_len * ty
    r_end = float(np.hypot(x1, y1))
    theta_end = float(np.arctan2(y1, x1))
    return MarkerStickGeometry(
        theta=theta,
        r=r,
        theta_end=theta_end,
        r_end=r_end,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        rotation_deg=theta_deg - 90.0,
        mb_negative=bool(metrics['MBonSDQ'] < 0),
    )


def validate_taylor_metrics(metrics: Mapping[str, Any]) -> None:
    """Validate Taylor diagram metrics keys, ddof and consistency identities."""
    missing = TAYLOR_REQUIRED_METRICS - set(metrics.keys())
    if missing:
        raise ValueError(f'Missing metrics: {set(missing)}')
    if metrics['ddof'] not in (0, 1):
        raise ValueError(f"metrics['ddof'] must be 0 or 1, got {metrics['ddof']!r}")
    f = metrics['n'] / (metrics['n'] - metrics['ddof'])
    k = metrics['MSDonOSD']
    consistency_pairs = (
        (metrics['RMSDonOSD'] ** 2, metrics['URMSDonOSD'] ** 2 / f + metrics['MBonOSD'] ** 2),
        (metrics['URMSDonOSD'] ** 2, k**2 + 1 - 2 * k * metrics['CC']),
        *(
            (metrics[f'{key}onOSD'] * metrics['OSD'], metrics[key])
            for key in ('MSD', 'RMSD', 'URMSD', 'MB')
        ),
    )
    if any(not np.isclose(a, b) for a, b in consistency_pairs):
        raise ValueError(
            'Inconsistent metrics: must satisfy (RMSD/OSD)² = (URMSD/OSD)²/f + (MB/OSD)² '
            '(f = n/(n-ddof)), (URMSD/OSD)² = (MSD/OSD)² + 1 - 2*(MSD/OSD)*CC, and '
            'XonOSD = X/OSD for X = MSD, RMSD, URMSD, MB'
        )


def taylor_markerstick_geometry(
    metrics: Mapping[str, Any],
    *,
    left_quadrant: bool,
    normalized: bool,
    star_r: float,
    patternonly: bool = False,
    validate: bool = True,
    make_fn_name: str = 'make_fig_axes',
) -> MarkerStickGeometry:
    """Validate Taylor metrics and compute Cartesian/polar markerstick coordinates."""
    if validate:
        validate_taylor_metrics(metrics)
    check_patternonly_markerstick(metrics['MBonOSD'], patternonly, make_fn_name)
    cc_val = float(metrics['CC'])
    if not left_quadrant and cc_val < -RING_TOL:
        raise ValueError(
            f"CC={metrics['CC']!r} < 0 is outside a diagram without the left quadrant; pass the "
            f"metrics for all markersticks to {make_fn_name}(), or use "
            f"{make_fn_name}(..., left_quadrant=True)"
        )
    if normalized:
        r = float(metrics['MSDonOSD'])
        mb = float(metrics['MBonOSD'])
    else:
        if not np.isclose(metrics['OSD'], star_r):
            raise ValueError(
                f"metrics['OSD']={metrics['OSD']!r} differs from the diagram's osd={star_r!r}"
            )
        r = float(metrics['MSD'])
        mb = float(metrics['MB'])

    cc_min = 0.0 if not left_quadrant else -1.0
    theta = float(np.arccos(np.clip(cc_val, cc_min, 1.0)))
    x0 = float(r * np.cos(theta))
    y0 = float(r * np.sin(theta))
    d = float(np.hypot(x0 - star_r, y0))
    ex, ey = (0.0, 1.0) if np.isclose(d / star_r, 0.0) else ((x0 - star_r) / d, y0 / d)
    # stick: tangent to the circle about the star, clockwise about it if MB > 0
    x1 = x0 + mb * ey
    y1 = y0 - mb * ex
    r_end = float(np.hypot(x1, y1))
    theta_end = float(np.arctan2(y1, x1))
    return MarkerStickGeometry(
        theta=theta,
        r=r,
        theta_end=theta_end,
        r_end=r_end,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        rotation_deg=float(np.degrees(np.arctan2(ey, ex)) - 90.0),
        mb_negative=bool(mb < 0),
    )


def vd(theta_deg: Any, r: Any) -> Any:
    """|VD| = 1 - VS at diagram position (theta in degrees, r = URMSD/SDQ)."""
    # singular on r = 1 (CC = 0 there, so VS is not encoded); the white unit circle, or
    # without the outer ring the outer boundary, covers it
    alpha = np.abs((theta_deg - 90.0) / 135.0)
    base = np.abs(1 - r**2)
    return 1 - base**alpha


def cc(theta_deg: Any, r: Any) -> Any:
    """CC at diagram position (theta in degrees, r = URMSD/SDQ)."""
    base = np.abs(1 - r**2)
    alpha = np.where(theta_deg <= 90.0, (theta_deg + 45.0) / 135.0, (225.0 - theta_deg) / 135.0)
    val = base**alpha
    return np.where(r <= 1, val, -val)


def fmt_tick_k(k: float) -> str:
    """Grayscale bar tick label for MSD/OSD ratio k: '∞', or 3 - (integer digits) decimals,
    min 0."""
    if np.isinf(k):
        return '∞'

    def decimals_for(x: float) -> int:
        return max(0, 3 - max(1, len(str(int(abs(x))))))

    # count integer digits after rounding, which can add one (9.996 -> 10.0, not 10.00)
    decimals = decimals_for(round(float(k), decimals_for(k)))
    return f'{k:.{decimals}f}'


def msd_on_osd_ticks(vd_steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (tick_x, tick_k) for the mirrored MSD/OSD grayscale bar on x in [0, 1]."""
    n_bins = len(vd_steps) - 1
    x_right = 0.5 + 0.5 * np.linspace(0.0, 1.0, n_bins + 1)
    x_left = 0.5 - 0.5 * np.linspace(0.0, 1.0, n_bins + 1)[::-1]
    vs_steps = 1.0 - np.asarray(vd_steps, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        k_right = np.where(vs_steps == 0.0, np.inf, (1.0 + np.sqrt(1.0 - vs_steps**2)) / vs_steps)
    k_left = (1.0 / k_right)[::-1]
    tick_x = np.concatenate((x_left, x_right[1:]))
    tick_k = np.concatenate((k_left, k_right[1:]))
    return tick_x, tick_k


def gray_hex(level: float) -> str:
    """Convert a grayscale fraction in [0, 1] to a '#rrggbb' hex string."""
    channel = round(float(np.clip(level, 0.0, 1.0)) * 255)
    return f'#{channel:02x}{channel:02x}{channel:02x}'


def cc_contour_xy(level: float, n_half: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Analytic Cartesian (x, y) coordinates for a constant-CC contour across [-45°, 225°]."""
    if not -1.0 < level < 1.0:
        raise ValueError(f'CC contour level must be strictly between -1 and 1, got {level!r}')
    if level == 0.0:
        theta = np.deg2rad(np.linspace(THETA_MIN_DEG, THETA_MAX_DEG, 2 * n_half - 1))
        return np.cos(theta), np.sin(theta)

    # cluster points near alpha = 0 (theta = -45°) where the curve bends sharply toward r = 1
    alpha = np.linspace(0.0, 1.0, n_half) ** 2
    theta_right = np.deg2rad(THETA_MIN_DEG + 135.0 * alpha)
    r = np.empty_like(alpha)
    r[0] = 1.0
    with np.errstate(under='ignore'):
        if level > 0.0:
            r[1:] = np.sqrt(np.maximum(0.0, 1.0 - level ** (1.0 / alpha[1:])))
        else:
            r[1:] = np.sqrt(1.0 + (-level) ** (1.0 / alpha[1:]))
    x_right = r * np.cos(theta_right)
    y_right = r * np.sin(theta_right)
    # mirror across x = 0 so the contour is a single polyline from -45° to 225°
    x = np.concatenate((x_right, -x_right[-2::-1]))
    y = np.concatenate((y_right, y_right[-2::-1]))
    return x, y


def _vd_curve_right(
    v: float, inner: bool, beta: np.ndarray, theta_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Right-half constant-|VD| boundary curve from theta = 90° (beta=0) to -45° (beta=1)."""
    if v <= 0.0:
        if inner:
            return np.array([0.0, 0.0]), np.array([1.0, 0.0])
        x_arc = R_MAX * np.cos(theta_rad)
        y_arc = R_MAX * np.sin(theta_rad)
        return np.concatenate(([0.0], x_arc)), np.concatenate(([1.0], y_arc))
    if v >= 1.0:
        return np.cos(theta_rad), np.sin(theta_rad)

    s = 1.0 - v
    r = np.empty_like(beta)
    r[0] = 1.0
    with np.errstate(under='ignore'):
        power = s ** (1.0 / beta[1:])
    r[1:] = np.sqrt(np.maximum(0.0, 1.0 - power)) if inner else np.sqrt(1.0 + power)
    return r * np.cos(theta_rad), r * np.sin(theta_rad)


def vd_band_polygons(
    vd_steps: np.ndarray = DEFAULT_VD_STEPS,
    gray_min: float = DEFAULT_VD_GRAY_MIN,
    gray_max: float = DEFAULT_VD_GRAY_MAX,
    n_pts: int = 160,
    *,
    outer_ring: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Analytic Cartesian polygons (xs, ys, hex_colors) for the discrete |VD| gray bands."""
    steps = np.asarray(vd_steps, dtype=float)
    n_bins = len(steps) - 1
    gray_steps = np.linspace(gray_max, gray_min, n_bins)
    beta = np.linspace(0.0, 1.0, n_pts) ** 2
    theta_rad = np.deg2rad(90.0 - 135.0 * beta)
    rings = (True, False) if outer_ring else (True,)

    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    colors: list[str] = []

    for j in range(n_bins):
        v_lo = float(steps[j])
        v_hi = float(steps[j + 1])
        color = gray_hex(float(gray_steps[j]))
        for inner in rings:
            x_lo, y_lo = _vd_curve_right(v_lo, inner, beta, theta_rad)
            x_hi, y_hi = _vd_curve_right(v_hi, inner, beta, theta_rad)
            x_poly = np.concatenate((x_lo, x_hi[::-1]))
            y_poly = np.concatenate((y_lo, y_hi[::-1]))
            # right half
            xs_list.append(x_poly)
            ys_list.append(y_poly)
            colors.append(color)
            # left half (mirror across x = 0)
            xs_list.append(-x_poly[::-1])
            ys_list.append(y_poly[::-1])
            colors.append(color)

    return xs_list, ys_list, colors


def normalize_metrics_input(
    metrics: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[str] | None]:
    """Normalize a sequence or {label: metrics_dict} mapping into (metrics_list, dict_keys)."""
    if isinstance(metrics, Mapping):
        keys = [str(k) for k in metrics]
        items = list(metrics.values())
        if not all(isinstance(m, Mapping) for m in items):
            raise TypeError(
                'metrics mapping values must be calculate_metrics() dicts '
                '(did you pass a single metrics dict instead of a sequence?)'
            )
        return items, keys
    if isinstance(metrics, (str, bytes)) or not isinstance(metrics, Sequence):
        raise TypeError(
            'metrics must be a sequence of calculate_metrics() dicts or a {label: dict} mapping'
        )
    items = list(metrics)
    if not all(isinstance(m, Mapping) for m in items):
        raise TypeError('each element of metrics must be a calculate_metrics() dict')
    return items, None


def extract_color_values(
    color_by: str | Sequence[float],
    metrics_list: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, str | None]:
    """Extract numeric color values and inferred label from a metric key or value sequence."""
    if isinstance(color_by, str):
        missing = [i for i, m in enumerate(metrics_list) if color_by not in m]
        if missing:
            raise KeyError(f'color_by key {color_by!r} not found in metrics[{missing[0]}]')
        return np.asarray([float(m[color_by]) for m in metrics_list], dtype=float), color_by
    if np.ndim(color_by) == 0:  # not a list, tuple, array or Series
        raise TypeError('color_by must be a metric key string or a sequence of numbers')
    vals = np.asarray(color_by, dtype=float)
    if vals.ndim != 1 or len(vals) != len(metrics_list):
        raise ValueError(
            f'color_by length ({vals.shape if vals.ndim != 1 else len(vals)}) '
            f'must match metrics length ({len(metrics_list)})'
        )
    return vals, None


def resolve_color_limits(
    values: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[float, float]:
    """Compute finite (lo, hi) limits from values and optional explicit vmin/vmax."""
    finite = values[np.isfinite(values)]
    if vmin is None and len(finite) == 0:
        raise ValueError('color_by contains no finite values')
    if vmax is None and len(finite) == 0:
        raise ValueError('color_by contains no finite values')
    lo = float(np.min(finite)) if vmin is None else float(vmin)
    hi = float(np.max(finite)) if vmax is None else float(vmax)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError(f'vmin and vmax must be finite, got ({lo!r}, {hi!r})')
    if lo > hi:
        raise ValueError(f'vmin ({lo!r}) must be <= vmax ({hi!r})')
    return lo, hi
