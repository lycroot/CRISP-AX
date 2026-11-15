"""FeitCSI DAT reader and relative FTM timing from the original R1 implementation."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import struct,math
HEADER_SIZE=272
FTM_TICK_S=3.125e-9
UINT32_MOD=1 << 32
class CSIAnalysisError(ValueError):
    """Malformed input or an estimate that cannot be calculated reliably."""

def read_dat(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strict little-endian reader; return (packet,RX,TX,carrier) complex CSI."""
    packets, clocks, flags, timestamps = [], [], [], []
    shape = None
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        while True:
            raw = handle.read(HEADER_SIZE)
            if not raw:
                break
            index = len(packets)
            if len(raw) != HEADER_SIZE:
                raise CSIAnalysisError(f"packet {index}: truncated 272-byte header")
            size = struct.unpack_from("<I", raw, 0)[0]
            rx, tx, carriers = raw[46], raw[47], struct.unpack_from("<I", raw, 52)[0]
            current_shape = (rx, tx, carriers)
            if min(current_shape) <= 0 or size != 4 * rx * tx * carriers:
                raise CSIAnalysisError(f"packet {index}: invalid dimensions/payload size")
            if size > file_size - handle.tell():
                raise CSIAnalysisError(f"packet {index}: truncated CSI payload")
            if shape is not None and shape != current_shape:
                raise CSIAnalysisError(f"packet {index}: changed dimensions {shape} -> {current_shape}")
            shape = current_shape
            data = handle.read(size)
            if len(data) != size:
                raise CSIAnalysisError(f"packet {index}: truncated CSI payload")
            components = np.frombuffer(data, dtype="<i2").reshape(*shape, 2)
            packet = components[..., 0].astype(np.float64) + 1j * components[..., 1]
            packets.append(packet)
            clocks.append(struct.unpack_from("<I", raw, 8)[0])
            timestamps.append(struct.unpack_from("<Q", raw, 12)[0])
            flags.append(struct.unpack_from("<I", raw, 92)[0])
    if not packets:
        raise CSIAnalysisError("no CSI packets")
    return np.stack(packets), np.asarray(clocks, dtype=np.uint32), {
        "dimensions_rx_tx_carriers": list(shape),
        "payload_axis_order": ["packet", "rx", "tx", "subcarrier"],
        "unique_rate_flags": sorted(set(flags)),
        "host_timestamp_nonzero_count": sum(value != 0 for value in timestamps),
    }

def unwrap_ftm(clocks: np.ndarray) -> tuple[np.ndarray, dict]:
    """Unwrap a uint32 FTM counter without discarding bad intervals.

    Modular increments must lie in (0, 2**31). Counter resets which are
    observationally identical to a wrap cannot be distinguished from these
    counters alone; this method does not certify the oscillator time scale.
    """
    raw = np.asarray(clocks)
    if raw.ndim != 1 or len(raw) < 2:
        raise CSIAnalysisError("at least two FTM counters are required")
    if not np.issubdtype(raw.dtype, np.integer) or np.any(raw < 0) or np.any(raw >= UINT32_MOD):
        raise CSIAnalysisError("FTM counters must be uint32-valued integers")
    values = raw.astype(np.int64)
    delta = (np.diff(values) + UINT32_MOD) % UINT32_MOD
    zeros = np.flatnonzero(delta == 0)
    backwards = np.flatnonzero(delta >= (1 << 31))
    if zeros.size:
        raise CSIAnalysisError(f"duplicate FTM counters at intervals {zeros[:10].tolist()}")
    if backwards.size:
        raise CSIAnalysisError(
            f"FTM backward/reset or ambiguous >= half-cycle gaps at intervals {backwards[:10].tolist()}"
        )
    seconds = np.concatenate(([0.0], np.cumsum(delta, dtype=np.float64) * FTM_TICK_S))
    gaps = delta * FTM_TICK_S
    return seconds, {
        "ftm_tick_s": FTM_TICK_S,
        "ftm_wrap_count": int(np.count_nonzero(np.diff(values) < 0)),
        "max_gap_s": float(np.max(gaps)),
        "median_gap_s": float(np.median(gaps)),
        "gaps_gt_100ms": int(np.count_nonzero(gaps > 0.1)),
        "gaps_gt_200ms": int(np.count_nonzero(gaps > 0.2)),
        "packet_rate_hz": float((len(seconds) - 1) / seconds[-1]),
    }
