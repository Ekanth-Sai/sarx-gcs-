#!/usr/bin/env python3
"""KML Polygon / N-Point Region Coverage (Lawnmower) Path Generator.

Parses a KML file containing >=3 boundary vertices (either a <Polygon> ring or
<Placemark><Point> entries), preserves or repairs perimeter vertex ordering into
a non-self-intersecting closed polygon in local North/East meters, and
generates a back-and-forth (boustrophedon) sweep path covering the entire
enclosed region — including convex and concave N-point boundaries.

Can also be run standalone from the CLI to export an ordered waypoint .kml
file for visual inspection in Google Earth / Mission Planner or direct flight
with scout_sweep.py.
"""

from __future__ import annotations

import argparse
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Optional, Tuple


EARTH_RADIUS_M = 6371000.0


@dataclass
class CoveragePlan:
    boundary_latlon: List[Tuple[float, float]]
    waypoints_latlon: List[Tuple[float, float]]
    area_m2: float
    sweep_angle_deg: float
    spacing_m: float
    total_distance_m: float
    strip_count: int = 0


def _meters_per_deg(lat_deg: float) -> Tuple[float, float]:
    lat_rad = math.radians(lat_deg)
    m_per_deg_lat = (
        111132.92 - 559.82 * math.cos(2 * lat_rad) + 1.175 * math.cos(4 * lat_rad)
    )
    m_per_deg_lon = 111412.84 * math.cos(lat_rad) - 93.5 * math.cos(3 * lat_rad)
    return m_per_deg_lat, max(1.0, m_per_deg_lon)


def _parse_coord_text(text: str) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for token in (text or "").strip().split():
        parts = token.split(",")
        if len(parts) < 2:
            continue
        try:
            lon = float(parts[0])
            lat = float(parts[1])
        except ValueError:
            continue
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        if not any(abs(lat - p[0]) < 1e-8 and abs(lon - p[1]) < 1e-8 for p in pts):
            pts.append((lat, lon))
    return pts


def parse_kml_boundary_with_kind(
    kml_path: str,
) -> Tuple[List[Tuple[float, float]], bool]:
    """Extract boundary vertices and whether they came from an ordered <Polygon>.

    Returns:
        (vertices_latlon, is_ordered_polygon)
    """
    tree = ET.parse(kml_path)
    root = tree.getroot()

    # 1. Prefer an explicit <Polygon> boundary (preserves concave/N-gon perimeter order)
    for elem in root.iter():
        if elem.tag.split("}")[-1] == "Polygon":
            for child in elem.iter():
                if child.tag.split("}")[-1] == "coordinates" and (child.text or "").strip():
                    pts = _parse_coord_text(child.text or "")
                    if len(pts) >= 3:
                        return pts, True

    # 2. Fall back to <Point> placemarks (e.g., 4+ boundary pins dropped in Google Earth)
    point_pts: List[Tuple[float, float]] = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] == "Point":
            for child in elem.iter():
                if child.tag.split("}")[-1] == "coordinates" and (child.text or "").strip():
                    for lat, lon in _parse_coord_text(child.text or ""):
                        if not any(
                            abs(lat - p[0]) < 1e-8 and abs(lon - p[1]) < 1e-8
                            for p in point_pts
                        ):
                            point_pts.append((lat, lon))
    if len(point_pts) >= 3:
        return point_pts, False

    # 3. Last resort: collect all <coordinates>
    all_pts: List[Tuple[float, float]] = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] != "coordinates":
            continue
        for lat, lon in _parse_coord_text(elem.text or ""):
            if not any(
                abs(lat - p[0]) < 1e-8 and abs(lon - p[1]) < 1e-8 for p in all_pts
            ):
                all_pts.append((lat, lon))
    return all_pts, False


def parse_kml_boundary(kml_path: str) -> List[Tuple[float, float]]:
    """Extract unique (lat, lon) boundary vertices from a KML file.

    Supports both:
      - <Polygon>...<coordinates>lon,lat[,alt] ...</coordinates>
      - Separate <Placemark><Point><coordinates>lon,lat[,alt]</coordinates>
    """
    pts, _ = parse_kml_boundary_with_kind(kml_path)
    return pts


def order_polygon_ccw(points_xy: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Order polygon vertices counter-clockwise around their centroid."""
    if len(points_xy) <= 2:
        return list(points_xy)
    cx = sum(p[0] for p in points_xy) / len(points_xy)
    cy = sum(p[1] for p in points_xy) / len(points_xy)
    return sorted(points_xy, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def _segments_intersect(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
) -> bool:
    """Return True if closed segments AB and CD properly intersect."""
    def orient(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_seg(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> bool:
        return (
            min(p[0], r[0]) - 1e-9 <= q[0] <= max(p[0], r[0]) + 1e-9
            and min(p[1], r[1]) - 1e-9 <= q[1] <= max(p[1], r[1]) + 1e-9
        )

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)

    if ((o1 > 1e-9 and o2 < -1e-9) or (o1 < -1e-9 and o2 > 1e-9)) and (
        (o3 > 1e-9 and o4 < -1e-9) or (o3 < -1e-9 and o4 > 1e-9)
    ):
        return True
    if abs(o1) <= 1e-9 and on_seg(a, c, b):
        return True
    if abs(o2) <= 1e-9 and on_seg(a, d, b):
        return True
    if abs(o3) <= 1e-9 and on_seg(c, a, d):
        return True
    if abs(o4) <= 1e-9 and on_seg(c, b, d):
        return True
    return False


def _is_simple_polygon(poly_xy: List[Tuple[float, float]]) -> bool:
    """Check that no non-adjacent polygon edges intersect."""
    n = len(poly_xy)
    if n < 3:
        return False
    for i in range(n):
        a = poly_xy[i]
        b = poly_xy[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            c = poly_xy[j]
            d = poly_xy[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return False
    return True


def _signed_area_m2(poly_xy: List[Tuple[float, float]]) -> float:
    n = len(poly_xy)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x1, y1 = poly_xy[i]
        x2, y2 = poly_xy[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return area2 * 0.5


def polygon_area_m2(poly_xy: List[Tuple[float, float]]) -> float:
    """Shoelace formula for polygon area in square meters."""
    return abs(_signed_area_m2(poly_xy))


def _ensure_ccw(poly_xy: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    return list(reversed(poly_xy)) if _signed_area_m2(poly_xy) < 0.0 else list(poly_xy)


GEO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "geotag_vid_detection")
# Used only if the camera files cannot be read. A narrow lens gives closer lines.
FALLBACK_HFOV_DEG = 62.2


def default_hfov_deg(geo_dir: str = GEO_DIR) -> Tuple[float, str]:
    """Camera HFOV to plan with when none is given, and where it came from.

    Same order as the vision runner: the calibration file named in
    scout_config.yaml, then that config's camera.hfov_deg.
    """
    try:
        import yaml

        with open(os.path.join(geo_dir, "config", "scout_config.yaml"), encoding="utf-8") as f:
            cam = yaml.safe_load(f)["camera"]
        cal_name = cam.get("calibration_file")
        if cal_name:
            cal_path = os.path.join(geo_dir, cal_name)
            if os.path.isfile(cal_path):
                with open(cal_path, encoding="utf-8") as f:
                    cal = yaml.safe_load(f)
                width = cal.get("image_width") or cam["width"]
                hfov = 2.0 * math.degrees(math.atan(width / 2.0 / cal["K"][0][0]))
                return hfov, os.path.basename(cal_path)
        return float(cam["hfov_deg"]), "scout_config.yaml"
    except Exception as exc:
        print(f"[warn] Could not read the camera lens angle ({exc}); planning with {FALLBACK_HFOV_DEG} deg")
        return FALLBACK_HFOV_DEG, "fallback"


def compute_auto_spacing_m(
    alt_m: float,
    hfov_deg: Optional[float] = None,
    overlap: float = 0.30,
    min_spacing_m: float = 2.0,
    max_spacing_m: float = 25.0,
    center_circle_ratio: float = 1.0,
) -> float:
    """Compute sweep line spacing from altitude, camera HFOV, and desired overlap."""
    alt_m = max(1.0, float(alt_m))
    if hfov_deg is None:
        hfov_deg = default_hfov_deg()[0]
    hfov_rad = math.radians(max(10.0, min(170.0, float(hfov_deg))))
    swath_width = 2.0 * alt_m * math.tan(hfov_rad / 2.0)
    ratio = max(0.15, min(1.0, float(center_circle_ratio)))
    swath_width *= ratio
    ov = max(0.0, min(0.75, float(overlap)))
    spacing = swath_width * (1.0 - ov)
    return max(min_spacing_m, min(max_spacing_m, spacing))


def _rotate_pts(
    pts: List[Tuple[float, float]], angle_rad: float
) -> List[Tuple[float, float]]:
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    return [(x * ca - y * sa, x * sa + y * ca) for x, y in pts]


def _choose_best_sweep_angle_rad(poly_xy: List[Tuple[float, float]]) -> float:
    """Pick an edge direction that minimizes perpendicular span (fewest turns)."""
    n = len(poly_xy)
    best_score: Optional[Tuple[float, float]] = None
    best_ang = 0.0
    for i in range(n):
        x1, y1 = poly_xy[i]
        x2, y2 = poly_xy[(i + 1) % n]
        dx = x2 - x1
        dy = y2 - y1
        edge_len = math.hypot(dx, dy)
        if edge_len < 1e-6:
            continue
        ang = math.atan2(dy, dx)
        rot = _rotate_pts(poly_xy, -ang)
        ys = [p[1] for p in rot]
        perp_span = max(ys) - min(ys)
        score = (round(perp_span, 3), -edge_len)
        if best_score is None or score < best_score:
            best_score = score
            best_ang = ang
    return best_ang


def _scanline_x_intersections(
    poly: List[Tuple[float, float]], y: float
) -> List[float]:
    """Return sorted X intersections of horizontal line Y=y with polygon edges."""
    xs: List[float] = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 <= y < y2) or (y2 <= y < y1):
            t = (y - y1) / (y2 - y1)
            xs.append(x1 + t * (x2 - x1))
    xs.sort()
    return xs


def _scanline_intervals(
    poly: List[Tuple[float, float]], y: float, min_seg_len: float = 0.25
) -> List[Tuple[float, float]]:
    """Return sorted interior [x_left, x_right] intervals at scanline Y=y."""
    xs = _scanline_x_intersections(poly, y)
    if len(xs) % 2 == 1:
        xs = _scanline_x_intersections(poly, y + 1e-3)
    intervals: List[Tuple[float, float]] = []
    for k in range(0, len(xs) - 1, 2):
        xa, xb = xs[k], xs[k + 1]
        if xb - xa >= min_seg_len:
            intervals.append((xa, xb))
    return intervals


def _build_boustrophedon_legs(
    row_intervals: List[Tuple[float, List[Tuple[float, float]]]],
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Connect per-row intervals into continuous sub-region boustrophedon legs.

    Handles both simple convex regions (1 interval per row) and concave regions
    (e.g. L/U-shapes where a row splits into multiple arms) without flying back
    and forth across exterior gaps on every scanline.
    """
    # Build connected cells (chains of overlapping single intervals across adjacent rows)
    active_chains: List[List[Tuple[float, float, float]]] = []  # (y, x0, x1)
    finished_chains: List[List[Tuple[float, float, float]]] = []

    for y, ivs in row_intervals:
        if not ivs:
            finished_chains.extend(active_chains)
            active_chains = []
            continue

        used_iv = [False] * len(ivs)
        next_active: List[List[Tuple[float, float, float]]] = []

        # Match each active chain to overlapping intervals on this row
        chain_matches: List[List[int]] = []
        for chain in active_chains:
            _, cx0, cx1 = chain[-1]
            matches = [
                idx
                for idx, (ix0, ix1) in enumerate(ivs)
                if min(cx1, ix1) - max(cx0, ix0) > -0.2
            ]
            chain_matches.append(matches)

        # Count how many chains want each interval (detect merges)
        iv_claimers: List[List[int]] = [[] for _ in ivs]
        for c_idx, matches in enumerate(chain_matches):
            for i_idx in matches:
                iv_claimers[i_idx].append(c_idx)

        for c_idx, chain in enumerate(active_chains):
            matches = chain_matches[c_idx]
            # Extend 1-to-1 only (no split and no merge)
            if len(matches) == 1 and len(iv_claimers[matches[0]]) == 1:
                i_idx = matches[0]
                if not used_iv[i_idx]:
                    used_iv[i_idx] = True
                    ix0, ix1 = ivs[i_idx]
                    chain.append((y, ix0, ix1))
                    next_active.append(chain)
                    continue
            finished_chains.append(chain)

        for i_idx, (ix0, ix1) in enumerate(ivs):
            if not used_iv[i_idx]:
                next_active.append([(y, ix0, ix1)])

        active_chains = next_active

    finished_chains.extend(active_chains)

    if not finished_chains:
        return []

    # Order chains by nearest-neighbor between chain endpoints
    def chain_legs(
        chain: List[Tuple[float, float, float]], start_left: bool
    ) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        legs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for idx, (y, x0, x1) in enumerate(chain):
            go_right = (idx % 2 == 0) if start_left else (idx % 2 == 1)
            if go_right:
                legs.append(((x0, y), (x1, y)))
            else:
                legs.append(((x1, y), (x0, y)))
        return legs

    remaining = list(finished_chains)
    ordered_legs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

    first = remaining.pop(0)
    ordered_legs.extend(chain_legs(first, start_left=True))

    while remaining:
        cur = ordered_legs[-1][1]
        best_idx = 0
        best_rev = False
        best_start_left = True
        best_dist = float("inf")
        for idx, ch in enumerate(remaining):
            for rev in (False, True):
                top_row = ch[-1] if rev else ch[0]
                for sl in (True, False):
                    entry_x = top_row[1] if sl else top_row[2]
                    d = math.hypot(entry_x - cur[0], top_row[0] - cur[1])
                    if d < best_dist:
                        best_dist = d
                        best_idx = idx
                        best_rev = rev
                        best_start_left = sl
        nxt = remaining.pop(best_idx)
        if best_rev:
            nxt = list(reversed(nxt))
        ordered_legs.extend(chain_legs(nxt, start_left=best_start_left))

    return ordered_legs


def generate_coverage_plan(
    kml_path: str,
    alt_m: float,
    spacing_m: float = 0.0,
    hfov_deg: Optional[float] = None,
    overlap: float = 0.30,
    sweep_angle_deg: Optional[float] = None,
    wp_spacing_m: float = 0.0,
    start_latlon: Optional[Tuple[float, float]] = None,
    edge_margin_m: float = 0.0,
    center_circle_ratio: float = 1.0,
) -> CoveragePlan:
    """Generate a full-area lawnmower coverage plan inside an N-point KML boundary.

    Args:
        kml_path: Path to KML file containing >=3 boundary vertices (convex or concave).
        alt_m: Flight altitude (used for auto spacing when spacing_m <= 0).
        spacing_m: Distance between sweep lines in meters (<= 0 triggers auto).
        hfov_deg: Camera horizontal FOV for auto spacing.
        overlap: Desired swath overlap fraction [0..0.75].
        sweep_angle_deg: Explicit sweep direction in degrees (0=East, 90=North),
            or None to pick the polygon edge direction minimizing turns.
        wp_spacing_m: Optional intermediate waypoint subdivision along each leg.
        start_latlon: Optional start/home GPS point to choose the closest sweep end.
        edge_margin_m: Optional inward inset from top/bottom edges (default 0.0 = full edges).
        center_circle_ratio: Optional detection circle ratio (0..1) scaling auto spacing.
    """
    raw_pts, is_ordered_polygon = parse_kml_boundary_with_kind(kml_path)
    if len(raw_pts) < 3:
        raise ValueError(
            f"KML '{kml_path}' must contain at least 3 boundary points (got {len(raw_pts)})"
        )

    lat0 = sum(p[0] for p in raw_pts) / len(raw_pts)
    lon0 = sum(p[1] for p in raw_pts) / len(raw_pts)
    m_lat, m_lon = _meters_per_deg(lat0)

    # Convert (lat, lon) -> local (x_east, y_north) in meters
    raw_xy = [((lon - lon0) * m_lon, (lat - lat0) * m_lat) for lat, lon in raw_pts]

    if is_ordered_polygon or _is_simple_polygon(raw_xy):
        poly_xy = _ensure_ccw(raw_xy)
    else:
        poly_xy = order_polygon_ccw(raw_xy)

    area = polygon_area_m2(poly_xy)
    if area < 1.0:
        raise ValueError(f"Enclosed KML area is degenerate ({area:.2f} m^2)")

    eff_spacing = (
        float(spacing_m)
        if spacing_m > 0.0
        else compute_auto_spacing_m(
            alt_m,
            hfov_deg=hfov_deg,
            overlap=overlap,
            center_circle_ratio=center_circle_ratio,
        )
    )

    if sweep_angle_deg is None:
        angle_rad = _choose_best_sweep_angle_rad(poly_xy)
    else:
        angle_rad = math.radians(float(sweep_angle_deg))

    # Rotate polygon so sweep legs run horizontally (along rotated X)
    rot_poly = _rotate_pts(poly_xy, -angle_rad)
    ys = [p[1] for p in rot_poly]
    y_min, y_max = min(ys), max(ys)
    height_m = y_max - y_min

    # Build scanline Y coordinates covering [y_min, y_max] edge-to-edge
    eps_edge = min(0.25, max(0.02, height_m * 0.02))
    margin = max(eps_edge, min(float(edge_margin_m), height_m * 0.25))
    y_start = y_min + margin
    y_end = y_max - margin

    scan_ys: List[float] = []
    if y_end <= y_start:
        scan_ys = [(y_min + y_max) * 0.5]
    else:
        span = y_end - y_start
        num_lines = max(2, int(math.ceil(span / eff_spacing)) + 1)
        step = span / max(1, num_lines - 1)
        for i in range(num_lines):
            y_val = y_start + i * step
            if abs(y_val - y_min) < 1e-3:
                y_val += 1e-2
            if abs(y_val - y_max) < 1e-3:
                y_val -= 1e-2
            scan_ys.append(y_val)

    row_intervals: List[Tuple[float, List[Tuple[float, float]]]] = []
    for y in scan_ys:
        ivs = _scanline_intervals(rot_poly, y)
        row_intervals.append((y, ivs))

    legs_rot = _build_boustrophedon_legs(row_intervals)

    if not legs_rot:
        cx = sum(p[0] for p in poly_xy) / len(poly_xy)
        cy = sum(p[1] for p in poly_xy) / len(poly_xy)
        wps_xy = [(cx, cy)]
    else:
        flat_rot: List[Tuple[float, float]] = []
        for p_a, p_b in legs_rot:
            if wp_spacing_m > 0.0:
                seg_len = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])
                steps = max(1, int(math.ceil(seg_len / wp_spacing_m)))
                for s in range(steps + 1):
                    if (
                        s == 0
                        and flat_rot
                        and math.hypot(
                            flat_rot[-1][0] - p_a[0], flat_rot[-1][1] - p_a[1]
                        )
                        < 0.2
                    ):
                        continue
                    t = s / steps
                    flat_rot.append(
                        (
                            p_a[0] + t * (p_b[0] - p_a[0]),
                            p_a[1] + t * (p_b[1] - p_a[1]),
                        )
                    )
            else:
                flat_rot.append(p_a)
                if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) >= 0.25:
                    flat_rot.append(p_b)

        wps_xy = _rotate_pts(flat_rot, angle_rad)

    # Optionally reverse path if the end is closer to start_latlon than the start
    if start_latlon is not None and len(wps_xy) >= 2:
        sx = (start_latlon[1] - lon0) * m_lon
        sy = (start_latlon[0] - lat0) * m_lat
        d_first = math.hypot(wps_xy[0][0] - sx, wps_xy[0][1] - sy)
        d_last = math.hypot(wps_xy[-1][0] - sx, wps_xy[-1][1] - sy)
        if d_last < d_first:
            wps_xy.reverse()

    boundary_latlon = [(lat0 + y / m_lat, lon0 + x / m_lon) for x, y in poly_xy]
    waypoints_latlon = [(lat0 + y / m_lat, lon0 + x / m_lon) for x, y in wps_xy]

    total_dist = 0.0
    for i in range(1, len(wps_xy)):
        total_dist += math.hypot(
            wps_xy[i][0] - wps_xy[i - 1][0], wps_xy[i][1] - wps_xy[i - 1][1]
        )

    return CoveragePlan(
        boundary_latlon=boundary_latlon,
        waypoints_latlon=waypoints_latlon,
        area_m2=area,
        sweep_angle_deg=math.degrees(angle_rad) % 360.0,
        spacing_m=eff_spacing,
        total_distance_m=total_dist,
        strip_count=len(legs_rot),
    )


def export_waypoints_kml(
    waypoints_latlon: List[Tuple[float, float]],
    out_path: str,
    alt_m: float = 20.0,
    doc_name: str = "Scout Sweep Waypoints",
) -> str:
    """Export ordered sweep waypoints as a clean KML compatible with parse_kml().

    Emits only ordered <Placemark><Point> entries so Mission Planner, Google Earth,
    and saketh_servo.parse_kml() read the exact waypoint sequence without duplicate
    Polygon/LineString coordinates.
    """
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document>",
        f"  <name>{_xml_escape(doc_name)}</name>",
    ]
    for idx, (lat, lon) in enumerate(waypoints_latlon, 1):
        lines.extend(
            [
                "  <Placemark>",
                f"    <name>WP{idx}</name>",
                "    <Point>",
                f"      <coordinates>{lon:.8f},{lat:.8f},{alt_m:.2f}</coordinates>",
                "    </Point>",
                "  </Placemark>",
            ]
        )
    lines.extend(["</Document>", "</kml>", ""])

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Generate and export an ordered lawnmower sweep KML from an N-point boundary KML."
    )
    p.add_argument("--kml", required=True, help="Input boundary .kml file (>=3 points)")
    p.add_argument("--out", default="", help="Optional output waypoint .kml path")
    p.add_argument("--alt", type=float, default=15.0, help="Survey altitude in m (default 15)")
    p.add_argument(
        "--spacing",
        type=float,
        default=0.0,
        help="Strip spacing in meters (0 = auto from --alt, --hfov, --overlap)",
    )
    p.add_argument("--hfov", type=float, default=None,
                   help="Camera HFOV in degrees (default: from the camera calibration)")
    p.add_argument("--overlap", type=float, default=0.30, help="Swath overlap 0..0.75")
    p.add_argument(
        "--center-circle-ratio",
        type=float,
        default=1.0,
        help="Active center circle ratio 0.15..1.0 for auto spacing (e.g. 0.6 if --center-only)",
    )
    p.add_argument("--edge-margin", type=float, default=0.0, help="Inward edge margin in m")
    p.add_argument("--sweep-angle", default="auto", help="Sweep heading deg or 'auto'")
    p.add_argument("--wp-spacing", type=float, default=0.0, help="Mid-leg WP spacing in m (0=corners)")
    args = p.parse_args()

    angle: Optional[float] = None
    if str(args.sweep_angle).strip().lower() not in ("", "auto"):
        angle = float(args.sweep_angle)

    hfov_source = "--hfov"
    if args.hfov is None and args.spacing <= 0:
        args.hfov, hfov_source = default_hfov_deg()

    plan = generate_coverage_plan(
        kml_path=args.kml,
        alt_m=args.alt,
        spacing_m=args.spacing,
        hfov_deg=args.hfov,
        overlap=args.overlap,
        sweep_angle_deg=angle,
        wp_spacing_m=args.wp_spacing,
        edge_margin_m=args.edge_margin,
        center_circle_ratio=args.center_circle_ratio,
    )

    print("=" * 64)
    print("  KML COVERAGE PLANNER")
    print("=" * 64)
    print(f"  Input Boundary : {args.kml} ({len(plan.boundary_latlon)} vertices)")
    print(f"  Enclosed Area  : {plan.area_m2:.1f} m^2")
    print(f"  Sweep Angle    : {plan.sweep_angle_deg:.1f} deg")
    print(f"  Strip Spacing  : {plan.spacing_m:.2f} m")
    if args.spacing <= 0:
        print(f"  Camera HFOV    : {args.hfov:.2f} deg ({hfov_source})")
    print(f"  Strips / WPs   : {plan.strip_count} strips -> {len(plan.waypoints_latlon)} waypoints")
    print(f"  Total Distance : {plan.total_distance_m:.1f} m")
    print("-" * 64)
    for i, (lat, lon) in enumerate(plan.waypoints_latlon, 1):
        extra = ""
        if i > 1:
            plat, plon = plan.waypoints_latlon[i - 2]
            d = _haversine_m(plat, plon, lat, lon)
            brg = _bearing_deg(plat, plon, lat, lon)
            extra = f" | leg={d:5.1f}m @ {brg:5.1f} deg"
        print(f"  WP {i:2d}: lat={lat:.7f}, lon={lon:.7f}{extra}")
    print("=" * 64)

    if args.out:
        out_path = export_waypoints_kml(
            plan.waypoints_latlon,
            args.out,
            alt_m=args.alt,
            doc_name=f"Sweep ({os.path.basename(args.kml)})",
        )
        print(f"[ok] Exported {len(plan.waypoints_latlon)} waypoints -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
