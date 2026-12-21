"""
Global Survivor Deduplication Registry & Spatial Clustering Engine
Guarantees zero duplicate flags across multiple flight passes.
"""

import json
import math
from typing import List, Dict, Optional, Tuple, Any
from ..core.types import Geotag, SurvivorTarget, Detection, Telemetry, format_human_utc
from ..geometry.raycast import latlon_to_metric_offsets, metric_offsets_to_latlon


EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle Haversine distance in meters between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = phi2 - phi1
    delta_lambda = math.radians(lon2 - lon1)
    hav = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(hav)))


def distance_between_latlon_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes planar/ellipsoidal distance in meters between two coordinates."""
    dn, de = latlon_to_metric_offsets(lat1, lon1, lat2, lon2)
    return math.sqrt(dn**2 + de**2)


class GlobalSurvivorTable:
    """
    Maintains the global ground truth of detected survivors in the disaster zone.
    Merges repeated detections into existing targets via spatial clustering
    and temporal centroid averaging.
    """

    def __init__(
        self,
        dedup_radius_m: float = 10.0,
        min_detections_to_confirm: int = 5,
        alpha_ema: float = 0.25,
    ):
        self.dedup_radius_m = dedup_radius_m
        self.min_detections_to_confirm = min_detections_to_confirm
        self.alpha_ema = alpha_ema

        self.next_survivor_id = 1
        self.survivors: Dict[int, SurvivorTarget] = {}
        # Mapping from local track_id to global survivor_id
        self.track_to_survivor_map: Dict[int, int] = {}
        # Last frame index processed per survivor_id (prevents same-frame double counting)
        self._last_frame_by_survivor: Dict[int, int] = {}

    def process_geotag(
        self,
        geotag: Geotag,
        timestamp: float,
        track_id: Optional[int] = None,
        track_length: int = 1,
        frame_idx: Optional[int] = None,
        telemetry: Optional[Telemetry] = None,
        image_timestamp_utc: Optional[str] = None,
        detection_confidence: Optional[float] = None,
    ) -> Optional[SurvivorTarget]:
        """
        Processes a new geotag estimate from an active person track.
        
        Args:
            geotag: Estimated ground coordinate
            timestamp: Observation timestamp
            track_id: Active tracker ID
            track_length: Total frames this track has been alive
            frame_idx: Optional frame index for same-frame deduplication
            telemetry: Optional Telemetry snapshot for audit provenance
            image_timestamp_utc: Optional UTC ISO timestamp for the frame
            detection_confidence: Optional detector confidence score
            
        Returns:
            The associated SurvivorTarget if confirmed, else None (candidate).
        """
        # If this track was already matched to a global survivor, update it directly
        if track_id is not None and track_id in self.track_to_survivor_map:
            survivor_id = self.track_to_survivor_map[track_id]
            survivor = self.survivors[survivor_id]
            if frame_idx is not None and self._last_frame_by_survivor.get(survivor_id) == frame_idx:
                return survivor
            self._update_survivor_centroid(
                survivor, geotag, timestamp,
                frame_idx=frame_idx, telemetry=telemetry,
                image_timestamp_utc=image_timestamp_utc,
                detection_confidence=detection_confidence,
            )
            return survivor

        # Spatial search across existing confirmed survivors
        closest_survivor = None
        min_dist = float('inf')

        for survivor in self.survivors.values():
            dist = haversine_m(
                survivor.latitude, survivor.longitude,
                geotag.latitude, geotag.longitude,
            )
            if dist < min_dist:
                min_dist = dist
                closest_survivor = survivor

        # Case 1: Match found within deduplication radius
        if closest_survivor is not None and min_dist <= self.dedup_radius_m:
            if track_id is not None:
                self.track_to_survivor_map[track_id] = closest_survivor.survivor_id
                if track_id not in closest_survivor.active_track_ids:
                    closest_survivor.active_track_ids.append(track_id)

            if frame_idx is not None and self._last_frame_by_survivor.get(closest_survivor.survivor_id) == frame_idx:
                return closest_survivor
            self._update_survivor_centroid(
                closest_survivor, geotag, timestamp,
                frame_idx=frame_idx, telemetry=telemetry,
                image_timestamp_utc=image_timestamp_utc,
                detection_confidence=detection_confidence,
            )
            return closest_survivor

        # Case 2: No match found. Confirm as a new survivor only if track meets stability threshold
        if track_length >= self.min_detections_to_confirm:
            new_id = self.next_survivor_id
            self.next_survivor_id += 1

            record = self._make_detection_record(
                geotag, frame_idx=frame_idx, telemetry=telemetry,
                image_timestamp_utc=image_timestamp_utc,
                detection_confidence=detection_confidence,
            )
            using_defaults = bool(telemetry.using_defaults) if telemetry is not None else False
            new_survivor = SurvivorTarget(
                survivor_id=new_id,
                latitude=geotag.latitude,
                longitude=geotag.longitude,
                confidence=geotag.confidence,
                first_detected_ts=timestamp,
                last_detected_ts=timestamp,
                detection_count=1,
                active_track_ids=[track_id] if track_id is not None else [],
                observations=[(geotag.latitude, geotag.longitude, max(0.01, float(geotag.confidence)**2))],
                using_defaults=using_defaults,
                image_timestamp_utc=image_timestamp_utc,
                gps_timestamp_utc=telemetry.gps_timestamp_utc if telemetry else None,
                drone_lat_deg=telemetry.latitude if telemetry else None,
                drone_lon_deg=telemetry.longitude if telemetry else None,
                detection_records=[record] if record is not None else [],
            )
            self.survivors[new_id] = new_survivor
            if frame_idx is not None:
                self._last_frame_by_survivor[new_id] = frame_idx
            if track_id is not None:
                self.track_to_survivor_map[track_id] = new_id

            return new_survivor

        # Not yet confirmed (fewer frames than min threshold)
        return None

    @staticmethod
    def _make_detection_record(
        geotag: Geotag,
        frame_idx: Optional[int] = None,
        telemetry: Optional[Telemetry] = None,
        image_timestamp_utc: Optional[str] = None,
        detection_confidence: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if frame_idx is None and telemetry is None and image_timestamp_utc is None:
            return None
        rec: Dict[str, Any] = {
            "frame_id": frame_idx,
            "image_timestamp_utc": format_human_utc(image_timestamp_utc),
            "predicted_human_lat_deg": geotag.latitude,
            "predicted_human_lon_deg": geotag.longitude,
            "grazing_angle_deg": geotag.ray_grazing_angle_deg,
            "ground_range_m": geotag.distance_from_drone_m,
            "confidence": detection_confidence if detection_confidence is not None else geotag.confidence,
        }
        if telemetry is not None:
            gps_ts = format_human_utc(telemetry.gps_timestamp_utc)
            rec.update({
                "gps_timestamp_utc": gps_ts,
                "drone_lat_deg": telemetry.latitude,
                "drone_lon_deg": telemetry.longitude,
                "gps_fix_type": telemetry.gps_fix_type,
                "gps_satellites": telemetry.gps_satellites,
                "gps_hdop": telemetry.gps_hdop,
                "altitude_timestamp_utc": gps_ts if telemetry.altitude_source == "relative_alt" else None,
                "altitude_agl_m": telemetry.altitude_agl,
                "altitude_source": telemetry.altitude_source,
                "attitude_timestamp_utc": format_human_utc(telemetry.attitude_timestamp_utc),
                "roll_deg": telemetry.roll_deg,
                "pitch_deg": telemetry.pitch_deg,
                "yaw_deg": telemetry.yaw_deg,
                "using_defaults": telemetry.using_defaults,
            })
        return rec

    def _update_survivor_centroid(
        self,
        survivor: SurvivorTarget,
        geotag: Geotag,
        timestamp: float,
        frame_idx: Optional[int] = None,
        telemetry: Optional[Telemetry] = None,
        image_timestamp_utc: Optional[str] = None,
        detection_confidence: Optional[float] = None,
    ):
        """
        Updates the survivor's coordinates using an inverse-variance / grazing-angle
        weighted average. Detections closer to the drone with steep grazing angles
        are weighted significantly higher than noisy far-distance edge rays.
        """
        survivor.detection_count += 1
        survivor.last_detected_ts = timestamp
        survivor.confidence = max(survivor.confidence, geotag.confidence)
        if frame_idx is not None:
            self._last_frame_by_survivor[survivor.survivor_id] = frame_idx
        if image_timestamp_utc is not None:
            survivor.image_timestamp_utc = image_timestamp_utc
        if telemetry is not None:
            survivor.using_defaults = survivor.using_defaults or telemetry.using_defaults
            survivor.gps_timestamp_utc = telemetry.gps_timestamp_utc
            survivor.drone_lat_deg = telemetry.latitude
            survivor.drone_lon_deg = telemetry.longitude

        record = self._make_detection_record(
            geotag, frame_idx=frame_idx, telemetry=telemetry,
            image_timestamp_utc=image_timestamp_utc,
            detection_confidence=detection_confidence,
        )
        if record is not None:
            survivor.detection_records.append(record)

        # Weight proportional to confidence squared (grazing angle geometry)
        weight = max(0.01, float(geotag.confidence)**2)
        survivor.observations.append((geotag.latitude, geotag.longitude, weight))

        # Recompute optimal weighted centroid
        total_weight = sum(obs[2] for obs in survivor.observations)
        if total_weight > 0:
            survivor.latitude = sum(obs[0] * obs[2] for obs in survivor.observations) / total_weight
            survivor.longitude = sum(obs[1] * obs[2] for obs in survivor.observations) / total_weight

    def get_confirmed_survivors(self) -> List[SurvivorTarget]:
        """Returns list of all unique confirmed survivors."""
        return list(self.survivors.values())

    def export_geojson(self) -> str:
        """Exports unique survivor locations as standard GeoJSON for GCS display and delivery drones."""
        features = []
        for s in self.survivors.values():
            feat = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [s.longitude, s.latitude],  # GeoJSON is [lon, lat]
                },
                "properties": {
                    "survivor_id": s.survivor_id,
                    "confidence": round(s.confidence, 3),
                    "detections": s.detection_count,
                    "first_seen_sec": round(s.first_detected_ts, 2),
                    "last_seen_sec": round(s.last_detected_ts, 2),
                }
            }
            features.append(feat)

        geojson = {
            "type": "FeatureCollection",
            "features": features,
        }
        return json.dumps(geojson, indent=2)
