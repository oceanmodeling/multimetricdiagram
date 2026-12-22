"""Unit tests for backend-agnostic geometry, validation and color helpers."""

import numpy as np
import pytest

import multimetricdiagram as mmd
from multimetricdiagram._geometry import (
    R_MAX,
    auto_taylor_r_max,
    cc,
    cc_contour_xy,
    check_patternonly_metrics,
    check_positive,
    extract_color_values,
    fmt_tick_k,
    gray_hex,
    markerstick_geometry,
    msd_on_osd_ticks,
    nice_radius_ticks,
    normalize_metrics_input,
    resolve_color_limits,
    resolve_left_quadrant,
    resolve_outer_ring,
    resolve_taylor_scale,
    taylor_markerstick_geometry,
    vd,
    vd_band_polygons,
)
from multimetricdiagram.alt import taylor

OBS = np.array([1.0, 2.5, 3.0, 4.5, 6.0, 5.5, 7.0, 8.5])
MOD = np.array([1.5, 2.0, 3.8, 4.0, 6.5, 6.2, 6.9, 9.4])
MOD_NEG_CC = -MOD + 10.0


def test_markerstick_geometry_matches_identities():
    m = mmd.calculate_metrics(MOD, OBS)
    geom = markerstick_geometry(m)
    assert geom.r == pytest.approx(m['URMSDonSDQ'])
    assert np.hypot(geom.x0, geom.y0) == pytest.approx(geom.r)
    assert np.hypot(geom.x1 - geom.x0, geom.y1 - geom.y0) == pytest.approx(abs(m['MBonSDQ']))
    assert geom.mb_negative is (m['MBonSDQ'] < 0)


def test_markerstick_geometry_rejects_negative_cc_without_outer_ring():
    m = mmd.calculate_metrics(MOD_NEG_CC, OBS)
    assert m['CC'] < 0
    with pytest.raises(ValueError, match='outside a diagram without the outer ring'):
        markerstick_geometry(m, outer_ring=False)
    geom = markerstick_geometry(m, outer_ring=True)
    assert 1.0 < geom.r <= R_MAX


def test_resolve_outer_ring_and_left_quadrant():
    pos = mmd.calculate_metrics(MOD, OBS)
    neg = mmd.calculate_metrics(MOD_NEG_CC, OBS)
    assert resolve_outer_ring(None, []) is True
    assert resolve_outer_ring(None, [pos]) is False
    assert resolve_outer_ring(None, [pos, neg]) is True
    assert resolve_left_quadrant(None, []) is True
    assert resolve_left_quadrant(None, [pos]) is False
    assert resolve_left_quadrant(None, [pos, neg]) is True
    with pytest.raises(ValueError, match='outer_ring must be None'):
        resolve_outer_ring(1, [pos])
    with pytest.raises(ValueError, match='left_quadrant must be None'):
        resolve_left_quadrant(2, [pos])


def test_taylor_geometry_and_scale_helpers():
    tm = taylor.calculate_metrics(MOD, OBS)
    geom = taylor_markerstick_geometry(tm, left_quadrant=False, normalized=True, star_r=1.0)
    assert geom.r == pytest.approx(tm['MSDonOSD'])
    assert geom.theta == pytest.approx(np.arccos(tm['CC']))

    tm_zero = {**tm, 'CC': -1e-15}
    geom_clamped = taylor_markerstick_geometry(
        tm_zero, left_quadrant=False, normalized=True, star_r=1.0, validate=False
    )
    assert geom_clamped.theta == pytest.approx(np.pi / 2)
    assert geom_clamped.theta <= np.pi / 2

    assert resolve_taylor_scale(True, None, None, None, []) == (1.0, 1.5)
    assert auto_taylor_r_max([{'MSDonOSD': 1.2}], True, 1.0) == 1.5
    assert nice_radius_ticks(1.5)[-1] == pytest.approx(1.5)

    with pytest.raises(ValueError, match='must be a finite number > 0'):
        check_positive('r_max', 0.0)
    with pytest.raises(ValueError, match='patternonly=True'):
        check_patternonly_metrics([tm])


def test_vd_cc_and_ticks_helpers():
    assert vd(90.0, 0.5) == pytest.approx(0.0)
    assert cc(90.0, 0.5) == pytest.approx(0.75)
    assert fmt_tick_k(np.inf) == '∞'
    assert fmt_tick_k(1.0) == '1.00'
    tick_x, tick_k = msd_on_osd_ticks(np.linspace(0, 1, 11) ** 2)
    assert tick_x[0] == pytest.approx(0.0)
    assert tick_x[-1] == pytest.approx(1.0)
    assert np.isinf(tick_k[-1])


def test_normalize_metrics_input():
    m1 = mmd.calculate_metrics(MOD, OBS)
    m2 = mmd.calculate_metrics(MOD * 1.1, OBS)

    items, keys = normalize_metrics_input([m1, m2])
    assert items == [m1, m2] and keys is None

    items, keys = normalize_metrics_input({'A': m1, 'B': m2})
    assert items == [m1, m2] and keys == ['A', 'B']

    with pytest.raises(TypeError, match='single metrics dict'):
        normalize_metrics_input(m1)
    with pytest.raises(TypeError, match='sequence of calculate_metrics'):
        normalize_metrics_input('bad')  # type: ignore[arg-type]
    with pytest.raises(TypeError, match='each element of metrics'):
        normalize_metrics_input([m1, 42])  # type: ignore[list-item]


def test_extract_color_values_and_resolve_limits():
    m1 = mmd.calculate_metrics(MOD, OBS)
    m2 = mmd.calculate_metrics(MOD * 1.1, OBS)

    vals, label = extract_color_values('DIAS', [m1, m2])
    assert label == 'DIAS'
    assert np.allclose(vals, [m1['DIAS'], m2['DIAS']])

    vals, label = extract_color_values([10, 20], [m1, m2])
    assert label is None
    assert np.allclose(vals, [10.0, 20.0])

    assert resolve_color_limits(vals) == (10.0, 20.0)
    assert resolve_color_limits(vals, vmin=0, vmax=50) == (0.0, 50.0)

    with pytest.raises(KeyError, match='not found'):
        extract_color_values('NO_SUCH_KEY', [m1, m2])
    with pytest.raises(ValueError, match='must match metrics length'):
        extract_color_values([10], [m1, m2])
    with pytest.raises(TypeError, match='metric key string or a sequence'):
        extract_color_values(123, [m1, m2])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='no finite values'):
        resolve_color_limits(np.array([np.nan, np.inf]))
    with pytest.raises(ValueError, match='vmin .* must be <= vmax'):
        resolve_color_limits(vals, vmin=30.0, vmax=10.0)
    with pytest.raises(ValueError, match='must be finite'):
        resolve_color_limits(vals, vmin=np.nan, vmax=10.0)


def test_gray_hex_contours_and_vd_band_polygons():
    assert gray_hex(0.0) == '#000000'
    assert gray_hex(1.0) == '#ffffff'

    x0, y0 = cc_contour_xy(0.0)
    assert np.allclose(np.hypot(x0, y0), 1.0)
    xp, yp = cc_contour_xy(0.5)
    assert np.all(np.hypot(xp, yp) <= 1.0 + 1e-9)
    xn, yn = cc_contour_xy(-0.5)
    assert np.all(np.hypot(xn, yn) >= 1.0 - 1e-9)
    with pytest.raises(ValueError, match='strictly between -1 and 1'):
        cc_contour_xy(1.0)

    xs2, _ys2, _c2 = vd_band_polygons(outer_ring=True)
    xs1, ys1, c1 = vd_band_polygons(outer_ring=False)
    assert len(xs2) == 2 * len(xs1)
    assert len(xs1) == len(ys1) == len(c1)
    assert all(np.max(np.hypot(x, y)) <= 1.0 + 1e-9 for x, y in zip(xs1, ys1))
