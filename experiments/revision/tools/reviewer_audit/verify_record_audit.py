"""Independent SQL cross-check and interval boundary tests. No training imports."""
from __future__ import annotations
from paths import historical_cli_help
if __name__ == '__main__': historical_cli_help()

import csv
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from audit_baseline_records import interval_pairs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/baseline-record-audit"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    checks = {}
    # These fixtures exercise inclusive endpoints, nesting, and source identity;
    # an implementation that always returned an empty list would fail.
    fixture = [dict(sample_id="A", source_video="video/s01/x.mkv", frame_start=0, frame_end=9),
               dict(sample_id="B", source_video="video/s01/x.mkv", frame_start=9, frame_end=19),
               dict(sample_id="C", source_video="video/s01/x.mkv", frame_start=10, frame_end=12),
               dict(sample_id="D", source_video="video/s02/x.mkv", frame_start=0, frame_end=9),
               dict(sample_id="E", source_video="video/s01/x.mkv", frame_start=20, frame_end=29)]
    got = {(p["sample_id_a"], p["sample_id_b"], p["overlap_frames"]) for p in interval_pairs(fixture)}
    assert got == {("A", "B", 1), ("B", "C", 3)}, got
    checks["inclusive_boundary_nested_separate_source_and_adjacent_interval_fixture"] = True

    summary = json.loads((OUT / "audit-summary.json").read_text(encoding="utf-8"))
    evidence, release = Path(summary["evidence_root"]), Path(summary["release_root"])
    expected = read(release / "manifests/archive_index.csv")
    expected = [r for r in expected if r["person_id"] != "NONE"]
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE manifest(sid TEXT, person TEXT, action TEXT, session TEXT)")
    con.executemany("INSERT INTO manifest VALUES(?,?,?,?)", [(r["sample_id"], r["person_id"], r["action_id"], r["archive_session_id"]) for r in expected])
    con.execute("CREATE TABLE assignments(sid TEXT, person TEXT, action TEXT, session TEXT, part TEXT)")
    saved_files = sorted(evidence.glob("*/*/split_assignments.csv"))
    assert len(saved_files) == 65
    checked = []
    for file in saved_files:
        rows = read(file)
        con.execute("DELETE FROM assignments")
        con.executemany("INSERT INTO assignments VALUES(?,?,?,?,?)", [(r["sample_id"], r["person_id"], r["action_id"], r["archive_session"], r["split"]) for r in rows])
        assert con.execute("SELECT COUNT(*) FROM assignments").fetchone()[0] == 6960
        assert con.execute("SELECT sid FROM assignments GROUP BY sid HAVING COUNT(*) != 1").fetchall() == []
        assert con.execute("SELECT sid,person,action,session FROM assignments EXCEPT SELECT * FROM manifest").fetchall() == []
        assert con.execute("SELECT * FROM manifest EXCEPT SELECT sid,person,action,session FROM assignments").fetchall() == []
        assert con.execute("SELECT DISTINCT part FROM assignments").fetchall() and {r[0] for r in con.execute("SELECT DISTINCT part FROM assignments")} == {"train", "validation", "test"}
        if "loso" in file.parent.parent.name:
            assert con.execute("SELECT person FROM assignments GROUP BY person HAVING COUNT(DISTINCT part) > 1").fetchall() == []
        checked.append(str(file.relative_to(evidence)))
    checks["saved_split_csvs_verified_by_sql"] = len(checked)

    # Re-read original metadata independently; SQL range intersection is separate
    # from the auditor's active-interval sweep algorithm.
    intervals = []
    for row in expected:
        meta = json.loads((release / row["archive_metadata_path"]).read_text(encoding="utf-8-sig"))["slice_result"]
        intervals.append((row["sample_id"], meta["video_in_path"].replace("\\", "/").strip().lower(),
                          int(meta["frame_start_idx_padded"]), int(meta["frame_end_idx_padded"])))
    con.execute("CREATE TABLE intervals(sid TEXT, source TEXT, first INTEGER, last INTEGER)")
    con.executemany("INSERT INTO intervals VALUES(?,?,?,?)", intervals)
    con.execute("CREATE INDEX source_interval ON intervals(source,first,last)")
    overlap_count = con.execute("""SELECT COUNT(*) FROM intervals a JOIN intervals b
        ON a.source=b.source AND a.sid < b.sid
        WHERE a.first <= b.last AND b.first <= a.last""").fetchone()[0]
    assert overlap_count == summary["source_frame_overlap_pairs"] == 0
    checks["original_metadata_intervals_rechecked_by_sql"] = len(intervals)
    checks["overlap_pairs_by_sql"] = overlap_count

    video_inventory = read(OUT / "video-source-intervals-and-hashes.csv")
    assert {r["sample_id"] for r in video_inventory} == {r["sample_id"] for r in expected}
    hash_counts = Counter(r["video_sha256"] for r in video_inventory)
    assert "" not in hash_counts and len(hash_counts) == len(expected)
    assert sum(int(r["video_bytes"]) for r in video_inventory) == summary["video_bytes_hashed"]
    checks["video_hash_inventory_covers_all_human_samples"] = True
    checks["video_full_hash_inventory_has_no_repeated_sha256"] = True
    checks["video_bytes_were_not_rehashed_by_this_independent_checker"] = True
    for path, digest in summary["protected_file_sha256_before_and_after"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    checks["manuscript_and_rebuttal_unchanged"] = True
    checks["audit_script_sha256"] = hashlib.sha256((Path(__file__).parent / "audit_baseline_records.py").read_bytes()).hexdigest()
    checks["verification_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / "independent-verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
