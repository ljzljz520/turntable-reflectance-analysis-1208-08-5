"""只磨亮一面的实体样片：换扫描方向、反转帧序，仍稳稳认出同一物理面。"""
import numpy as np

from angdisk import fixtures
from angdisk.face import (DOT_MATCH_TOL_DEG, face_signature, match_faces,
                          texture_correlation)
from angdisk.model import Scan


def _scan(sample_id, face, direction, dot_angle_deg=None, *, seed=1, reverse_order=False):
    theta = np.linspace(13.0, 373.0, 1440)
    prof = lambda th: fixtures.face_profile(th, face, dot_angle_deg)
    s = fixtures.synth_scan(sample_id, direction, theta, prof,
                            apply_hysteresis=(direction < 0), noise_seed=seed)
    if reverse_order:
        s = Scan(name=sample_id + "-shuffled", direction=direction,
                 pulses_per_rev=s.pulses_per_rev, zero_count=s.zero_count,
                 t=s.t[::-1].copy(), count=s.count[::-1].copy(),
                 brightness=s.brightness[::-1].copy(), source=s.source)
    return s


def test_polished_face_matches_across_scan_directions():
    a = face_signature(_scan("P", "front", +1, dot_angle_deg=77.0, seed=11))
    b = face_signature(_scan("P", "front", -1, dot_angle_deg=77.0, seed=12))
    chk = match_faces(a, b)
    assert chk["same_physical_face"] is True
    assert chk["dot_presence_agree"] and a.has_dot and b.has_dot
    assert chk["dot_angle_err_deg"] <= DOT_MATCH_TOL_DEG
    assert chk["texture_correlation"] > 0.95


def test_polished_face_matches_under_reversed_frame_order():
    a = face_signature(_scan("P", "front", +1, dot_angle_deg=77.0, seed=21))
    b = face_signature(_scan("P", "front", +1, dot_angle_deg=77.0, seed=21,
                             reverse_order=True))
    assert match_faces(a, b)["same_physical_face"] is True


def test_polished_and_matte_are_never_confused():
    front = face_signature(_scan("S", "front", +1, dot_angle_deg=40.0, seed=31))
    back = face_signature(_scan("S", "back", -1, seed=32))
    chk = match_faces(front, back)
    assert chk["same_physical_face"] is False
    assert chk["level_within_tol"] is False
    assert chk["dot_presence_agree"] is False


def test_matte_back_matches_itself_across_directions():
    a = face_signature(_scan("M", "back", +1, seed=41))
    b = face_signature(_scan("M", "back", -1, seed=42))
    chk = match_faces(a, b)
    assert chk["same_physical_face"] is True
    assert not a.has_dot and not b.has_dot


def test_dotted_vs_undotted_polished_face_distinguished():
    dotted = face_signature(_scan("D", "front", +1, dot_angle_deg=120.0, seed=51))
    plain = face_signature(_scan("D", "front", +1, seed=52))
    chk = match_faces(dotted, plain)
    assert chk["same_physical_face"] is False
    assert chk["dot_presence_agree"] is False


def test_signature_is_direction_and_order_invariant():
    fwd = face_signature(_scan("I", "front", +1, dot_angle_deg=200.0, seed=61))
    rev = face_signature(_scan("I", "front", -1, dot_angle_deg=200.0, seed=62,
                               reverse_order=True))
    assert abs(fwd.level - rev.level) / fwd.level * 100 < 0.5
    assert texture_correlation(fwd, rev) > 0.95
    assert fwd.dot_angle_deg is not None
    assert abs((fwd.dot_angle_deg - rev.dot_angle_deg + 180) % 360 - 180) <= 1.0


def test_rotated_dot_still_same_face_signature_levels():
    """样片整体转动只移峰位，物理面纹理/水平签名不变，仍认同一面。"""
    a = face_signature(_scan("R", "front", +1, dot_angle_deg=30.0, seed=71))
    b = face_signature(_scan("R", "front", +1, dot_angle_deg=150.0, seed=72))
    chk = match_faces(a, b, compare_rotation=True)
    assert chk["same_physical_face"] is True
    # 默认严格模式下点位不重合
    assert match_faces(a, b)["same_physical_face"] is False
    assert chk["dot_angle_err_deg"] > 50.0      # 峰位确实跟随转动
