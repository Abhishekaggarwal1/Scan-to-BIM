"""Test that fails if any overlapping wall pairs remain after remove_overlapping_walls."""

import numpy as np
from scan_to_bim.bim.models import Level, Wall, Centerline, WallProvenance
from scan_to_bim.recognition.architectural.walls_phase1 import remove_overlapping_walls


def test_no_overlapping_wall_pairs_remain():
    walls = []
    for i in range(9):
        y = float(i * 3.0)
        walls.append(
            Wall(
                id=f"w-{i}-a", category="ArchitecturalWall", base_level_id="lvl-01",
                unconnected_height=3.0, thickness=0.20,
                centerline=Centerline(start_point=[0.0, y, 0.0], end_point=[6.0, y, 0.0]),
                provenance=WallProvenance(thickness_measured=True, confidence=0.95),
            )
        )
        walls.append(
            Wall(
                id=f"w-{i}-b", category="ArchitecturalWall", base_level_id="lvl-01",
                unconnected_height=3.0, thickness=0.20,
                centerline=Centerline(start_point=[0.5, y + 0.06, 0.0], end_point=[5.5, y + 0.06, 0.0]),
                provenance=WallProvenance(thickness_measured=False, confidence=0.70),
            )
        )

    deduped = remove_overlapping_walls(walls, max_perp_dist=0.15)
    assert len(deduped) == 9
    # Verify no remaining pair overlaps
    for i in range(len(deduped)):
        p1_s = np.array(deduped[i].centerline.start_point[:2])
        p1_e = np.array(deduped[i].centerline.end_point[:2])
        u1 = (p1_e - p1_s) / np.linalg.norm(p1_e - p1_s)
        n1 = np.array([-u1[1], u1[0]])
        for j in range(i + 1, len(deduped)):
            p2_s = np.array(deduped[j].centerline.start_point[:2])
            p2_e = np.array(deduped[j].centerline.end_point[:2])
            u2 = (p2_e - p2_s) / np.linalg.norm(p2_e - p2_s)
            if abs(float(np.dot(u1, u2))) > 0.98 and abs(float(np.dot(p2_s - p1_s, n1))) <= 0.15:
                ua = float(np.dot(p2_s - p1_s, u1))
                ub = float(np.dot(p2_e - p1_s, u1))
                ov = min(np.linalg.norm(p1_e - p1_s), max(ua, ub)) - max(0.0, min(ua, ub))
                assert ov < 0.5 * min(np.linalg.norm(p1_e - p1_s), np.linalg.norm(p2_e - p2_s))
