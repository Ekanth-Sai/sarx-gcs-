#!/usr/bin/env python3
"""KML Polygon / 4-Point Region Coverage (Lawnmower) Path Generator.

Parses a KML file containing 4 boundary endpoints (as Placemark Points or a
Polygon), orders them into a non-self-intersecting closed polygon in local
North/East meters, and generates a back-and-forth (boustrophedon) sweep path
covering the entire enclosed region.
"""

from __future__ import annotations

import math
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


def _meters_per_deg(lat_deg: float) -> Tuple[float, float]:
    lat_rad = math.radians(lat_deg)
    m_per_deg_lat = 111132.92 - 559.82 * math.cos(2 * lat_rad) + 1.175 * math.cos(4 * lat_rad)
    m_per_deg_lon = 111412.84 * math.cos(lat_rad) - 93.5 * math.cos(3 * lat_rad)
    return m_per_deg_lat, max(1.0, m_per_deg_lon)


def parse_kml_boundary(kml_path: str) -> List[Tuple[float, float]]:
    """Extract unique (lat, lon) boundary vertices from a KML file.

    Supports both:
      - Separate <Placemark><Point><coordinates>lon,lat[,alt]</coordinates>
      - <Polygon>...<coordinates>lon,lat[,alt] lon,lat[,alt] ...</coordinates>
    """
    tree = ET.parse(kml_path)
    root = tree.getroot()

    pts: List[Tuple[float, float]] = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] != "coordinates":
            continue
        text = (elem.text or "").strip()
        if not text:
            continue
        for token in text.split():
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
            # Deduplicate repeated vertices (e.g. closing vertex in Polygon)
            if not any(abs(lat - p[0]) < 1e-8 and abs(lon - p[1]) < 1e-8 for p in pts):
                pts.append((lat, lon))
    return pts


def order_polygon_ccw(points_xy: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Order polygon vertices counter-clockwise around their centroid."""
    if len(points_xy) <= 2:
        return list(points_xy)
    cx = sum(p[0] for p in points_xy) / len(points_xy)
    cy = sum(p[1] for p in points_xy) / len(points_xy)
    return sorted(points_xy, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def polygon_area_m2(poly_xy: List[Tuple[float, float]]) -> float:
    """Shoelace formula for polygon area in square meters."""
    n = len(poly_xy)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x1, y1 = poly_xy[i]
        x2, y2 = poly_xy[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) * 0.5


def compute_auto_spacing_m(
    alt_m: float,
    hfov_deg: float = 94.4,
    overlap: float = 0.30,
    min_spacing_m: float = 4.0,
    max_spacing_m: float = 25.0,
) -> float:
    """Compute sweep line spacing from altitude, camera HFOV, and desired overlap."""
    alt_m = max(1.0, float(alt_m))
    hfov_rad = math.radians(max(10.0, min(170.0, float(hfov_deg))))
    swath_width = 2.0 * alt_m * math.tan(hfov_rad / 2.0)
    ov = max(0.0, min(0.75, float(overlap)))
    spacing = swath_width * (1.0 - ov)
    return max(min_spacing_m, min(max_spacing_m, spacing))


def _choose_longest_edge_angle_rad(poly_xy: List[Tuple[float, float]]) -> float:
    """Choose sweep angle parallel to the longest polygon edge to minimize turns."""
    best_len = -1.0
    best_ang = 0.0
    n = len(poly_xy)
    for i in range(n):
        x1, y1 = poly_xy[i]
        x2, y2 = poly_xy[(i + 1) % n]
        dx = x2 - x1
        dy = y2 - y1
        edge_len = math.hypot(dx, dy)
        if edge_len > best_len:
            best_len = edge_len
            best_ang = math.atan2(dy, dx)
    return best_ang


def _rotate_pts(pts: List[Tuple[float, float]], angle_rad: float) -> List[Tuple[float, float]]:
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    return [(x * ca - y * sa, x * sa + y * ca) for x, y in pts]


def _scanline_x_intersections(poly: List[Tuple[float, float]], y: float) -> List[float]:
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


def generate_coverage_plan(
    kml_path: str,
    alt_m: float,
    spacing_m: float = 0.0,
    hfov_deg: float = 94.4,
    overlap: float = 0.30,
    sweep_angle_deg: Optional[float] = None,
    wp_spacing_m: float = 0.0,
    start_latlon: Optional[Tuple[float, float]] = None,
) -> CoveragePlan:
    """Generate a lawnmower coverage plan inside the enclosed KML boundary.

    Args:
        kml_path: Path to KML file containing >=3 boundary vertices (typically 4).
        alt_m: Flight altitude (used for auto spacing when spacing_m <= 0).
        spacing_m: Distance between sweep lines in meters (<= 0 triggers auto).
        hfov_deg: Camera horizontal FOV for auto spacing.
        overlap: Desired swath overlap fraction [0..0.75].
        sweep_angle_deg: Explicit sweep direction in degrees (0=East, 90=North),
            or None to align parallel to the longest polygon edge.
        wp_spacing_m: Optional intermediate waypoint subdivision along each leg.
        start_latlon: Optional start/home GPS point to choose the closest sweep end.
    """
    raw_pts = parse_kml_boundary(kml_path)
    if len(raw_pts) < 3:
        raise ValueError(
            f"KML '{kml_path}' must contain at least 3 boundary points (got {len(raw_pts)})"
        )

    lat0 = sum(p[0] for p in raw_pts) / len(raw_pts)
    lon0 = sum(p[1] for p in raw_pts) / len(raw_pts)
    m_lat, m_lon = _meters_per_deg(lat0)

    # Convert (lat, lon) -> local (x_east, y_north) in meters
    raw_xy = [((lon - lon0) * m_lon, (lat - lat0) * m_lat) for lat, lon in raw_pts]
    poly_xy = order_polygon_ccw(raw_xy)
    area = polygon_area_m2(poly_xy)
    if area < 1.0:
        raise ValueError(f"Enclosed KML area is degenerate ({area:.2f} m^2)")

    eff_spacing = (
        float(spacing_m)
        if spacing_m > 0.0
        else compute_auto_spacing_m(alt_m, hfov_deg=hfov_deg, overlap=overlap)
    )

    if sweep_angle_deg is None:
        angle_rad = _choose_longest_edge_angle_rad(poly_xy)
    else:
        # Convert navigation bearing/math angle to local x-axis rotation
        angle_rad = math.radians(float(sweep_angle_deg))

    # Rotate polygon so sweep legs run horizontally (along rotated X)
    rot_poly = _rotate_pts(poly_xy, -angle_rad)
    ys = [p[1] for p in rot_poly]
    y_min, y_max = min(ys), max(ys)
    height_m = y_max - y_min

    # Build scanline Y coordinates covering [y_min, y_max]
    scan_ys: List[float] = []
    inset = min(eff_spacing * 0.25, height_m * 0.15)
    y_start = y_min + inset
    y_end = y_max - inset
    if y_end <= y_start:
        scan_ys = [(y_min + y_max) * 0.5]
    else:
        span = y_end - y_start
        num_lines = max(2, int(math.ceil(span / eff_spacing)) + 1)
        step = span / max(1, num_lines - 1)
        for i in range(num_lines):
            y_val = y_start + i * step
            # Slight nudge away from exact top/bottom vertices for clean edge hits
            if abs(y_val - y_min) < 1e-3:
                y_val += 1e-2
            if abs(y_val - y_max) < 1e-3:
                y_val -= 1e-2
            scan_ys.append(y_val)

    # Intersect scanlines and alternate direction (boustrophedon)
    legs_rot: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for idx, y in enumerate(scan_ys):
        xs = _scanline_x_intersections(rot_poly, y)
        if len(xs) < 2:
            continue
        x_left, x_right = xs[0], xs[-1]
        if idx % 2 == 0:
            legs_rot.append(((x_left, y), (x_right, y)))
        else:
            legs_rot.append(((x_right, y), (x_left, y)))

    if not legs_rot:
        # Fallback: visit centroid if scanlines missed a sliver
        cx = sum(p[0] for p in poly_xy) / len(poly_xy)
        cy = sum(p[1] for p in poly_xy) / len(poly_xy)
        wps_xy = [(cx, cy)]
    else:
        # Flatten legs into waypoint list in local meters
        flat_rot: List[Tuple[float, float]] = []
        for p_a, p_b in legs_rot:
            if wp_spacing_m > 0.0:
                seg_len = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])
                steps = max(1, int(math.ceil(seg_len / wp_spacing_m)))
                for s in range(steps + 1):
                    if s == 0 and flat_rot and math.hypot(flat_rot[-1][0] - p_a[0], flat_rot[-1][1] - p_a[1]) < 0.2:
                        continue
                    t = s / steps
                    flat_rot.append((p_a[0] + t * (p_b[0] - p_a[0]), p_a[1] + t * (p_b[1] - p_a[1])))
            else:
                flat_rot.append(p_a)
                if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) >= 0.5:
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
        total_dist += math.hypot(wps_xy[i][0] - wps_xy[i - 1][0], wps_xy[i][1] - wps_xy[i - 1][1])

    return CoveragePlan(
        boundary_latlon=boundary_latlon,
        waypoints_latlon=waypoints_latlon,
        area_m2=area,
        sweep_angle_deg=math.degrees(angle_rad) % 360.0,
        spacing_m=eff_spacing,
        total_distance_m=total_dist,
    )
