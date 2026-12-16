"""Per-frame telemetry parameter audit logger (writes JSON Lines .jsonl files)."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from ..core.types import Telemetry, format_human_utc

_format_human_utc = format_human_utc


class TelemetryParameterLogger:
    """Buffers telemetry parameters and appends .jsonl lines periodically and on close."""

    def __init__(self, run_dir: str | Path, flush_interval: int = 10) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._names = ("altitude", "attitude", "gps")
        self._records: Dict[str, List[Dict[str, Any]]] = {name: [] for name in self._names}
        self._flush_interval = max(1, int(flush_interval))
        self._write_count = 0
        self._closed = False

    def _flush(self) -> None:
        for name, records in self._records.items():
            if not records:
                continue
            jsonl_path = self.run_dir / f"{name}.jsonl"
            with jsonl_path.open("a", encoding="utf-8") as fh:
                for row in records:
                    fh.write(json.dumps(row, allow_nan=False) + "\n")
            records.clear()

    def log(self, snapshot: Telemetry) -> None:
        if self._closed:
            return
        human_att_ts = _format_human_utc(snapshot.attitude_timestamp_utc)
        human_gps_ts = _format_human_utc(snapshot.gps_timestamp_utc)
        rows = {
            "altitude": {
                "gps_timestamp_utc": human_gps_ts,
                "altitude_agl_m": snapshot.altitude_agl,
                "altitude_source": snapshot.altitude_source,
                "using_defaults": snapshot.using_defaults,
            },
            "attitude": {
                "attitude_timestamp_utc": human_att_ts,
                "roll_deg": snapshot.roll_deg,
                "roll_rad": math.radians(snapshot.roll_deg),
                "pitch_deg": snapshot.pitch_deg,
                "pitch_rad": math.radians(snapshot.pitch_deg),
                "yaw_deg": snapshot.yaw_deg,
                "yaw_rad": math.radians(snapshot.yaw_deg),
                "using_defaults": snapshot.using_defaults,
            },
            "gps": {
                "gps_timestamp_utc": human_gps_ts,
                "lat_deg": snapshot.latitude,
                "lon_deg": snapshot.longitude,
                "fix_type": snapshot.gps_fix_type,
                "satellites": snapshot.gps_satellites,
                "hdop": snapshot.gps_hdop,
                "using_defaults": snapshot.using_defaults,
            },
        }
        for name, row in rows.items():
            self._records[name].append(row)
        self._write_count += 1
        if self._write_count % self._flush_interval == 0:
            self._flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._flush()
