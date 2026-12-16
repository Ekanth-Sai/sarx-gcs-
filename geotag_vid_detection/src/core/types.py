"""
Core Data Types for Drone Geotagging Pipeline
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, List, Tuple, Dict, Any
import numpy as np


def format_human_utc(ts: Optional[str]) -> Optional[str]:
    """Converts an ISO-8601 UTC timestamp to 'HH:MM:SS.mmm UTC'."""
    if not ts:
        return ts
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%H:%M:%S.%f")[:-3] + " UTC"
    except ValueError:
        return ts


@dataclass
class Telemetry:
    """Drone state at a specific timestamp or video frame."""
    timestamp: float                    # Unix epoch or video seconds
    latitude: float                     # Degrees (-90 to +90)
    longitude: float                    # Degrees (-180 to +180)
    altitude_agl: float                 # Height above ground level in meters
    yaw_deg: float                      # Heading in degrees [0, 360) (0 = North, 90 = East)
    pitch_deg: float                    # Pitch in degrees (positive = nose up)
    roll_deg: float                     # Roll in degrees (positive = right wing down)
    altitude_msl: Optional[float] = None # Altitude above mean sea level if available
    ground_speed: Optional[float] = None # Drone speed in m/s
    using_defaults: bool = False        # True if any required field fell back to configured default
    altitude_source: str = "default"    # "relative_alt" or "default"
    gps_fix_type: Optional[int] = None
    gps_satellites: Optional[int] = None
    gps_hdop: Optional[float] = None
    gps_timestamp_utc: Optional[str] = None
    attitude_timestamp_utc: Optional[str] = None


@dataclass
class BoundingBox:
    """Object detection bounding box."""
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    confidence: float
    class_id: int = 0                   # 0 for person in COCO
    class_name: str = "person"

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """
        Calculates ground contact point (the person's feet)
        Returns (u, v) in pixel coordinates.
        """
        u = (self.xmin + self.xmax) / 2.0
        v = self.ymax
        return u, v

    @property
    def center(self) -> Tuple[float, float]:
        """Bbox center (u, v)."""
        return (self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin


@dataclass
class Detection:
    """A detected object in a frame."""
    bbox: BoundingBox
    frame_idx: int
    timestamp: float
    track_id: Optional[int] = None


@dataclass
class Geotag:
    """Estimated geographic location on the ground."""
    latitude: float
    longitude: float
    distance_from_drone_m: float        # Slant range or horizontal ground distance
    east_offset_m: float                # Relative metric offset from drone
    north_offset_m: float
    elevation_agl_m: float = 0.0        # Ground elevation relative to drone takeoff
    confidence: float = 1.0
    ray_grazing_angle_deg: float = 0.0  # Angle between ray and ground surface


@dataclass
class SurvivorTarget:
    """A globally confirmed unique survivor in the disaster field."""
    survivor_id: int
    latitude: float
    longitude: float
    confidence: float
    first_detected_ts: float
    last_detected_ts: float
    detection_count: int
    active_track_ids: List[int] = field(default_factory=list)
    observations: List[Tuple[float, float, float]] = field(default_factory=list) # (lat, lon, weight)
    using_defaults: bool = False
    image_timestamp_utc: Optional[str] = None
    gps_timestamp_utc: Optional[str] = None
    drone_lat_deg: Optional[float] = None
    drone_lon_deg: Optional[float] = None
    detection_records: List[Dict[str, Any]] = field(default_factory=list)
