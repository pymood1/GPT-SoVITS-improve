"""Deterministic controls for paired alignment and reporting."""
import unittest

from tools.s1_pitch_guard import FramePitch
from tools.s1_pitch_pair import summarize_pair

WINDOWS = {"before": (0, 6), "dip": (6, 12), "after": (12, 18)}


def frame(hz=120):
    return FramePitch("voiced", hz)


def identity():
    return [(i, i, .01) for i in range(18)]


class MatchedPitchTests(unittest.TestCase):
    def test_real_dip_survives_local_time_offset(self):
        candidate = [frame()] * 6 + [frame(109)] * 6 + [frame(114)] * 6
        control = [frame()] * 19
        path = [(0, 0, .01)] + [(i, i + 1, .01) for i in range(18)]
        result = summarize_pair(candidate, control, path, WINDOWS)
        self.assertEqual(result["status"], "supported")
        self.assertAlmostEqual(result["excess_dip_semitones"], -1.665, delta=.015)

    def test_collapsed_dtw_does_not_count_duplicate_centers(self):
        path = [(i, i if i < 6 else i - min(i - 5, 3), .01) for i in range(18)]
        result = summarize_pair([frame()] * 18, [frame()] * 18, path, WINDOWS)
        self.assertEqual(result["windows"]["dip"]["unique_anchors"], 3)
        self.assertEqual(result["windows"]["dip"]["status"], "weak_alignment")
        self.assertNotIn("excess_dip_semitones", result)

    def test_alignment_cost_gates_coverage(self):
        path = [(i, i, .5 if i in (7, 8) else .01) for i in range(18)]
        result = summarize_pair([frame()] * 18, [frame()] * 18, path, WINDOWS)
        self.assertEqual(result["windows"]["dip"]["status"], "weak_alignment")

    def test_complementary_unvoiced_frames_do_not_pass(self):
        left = right = [frame()] * 18
        left, right = list(left), list(right)
        left[7] = right[8] = FramePitch("unvoiced")
        result = summarize_pair(left, right, identity(), WINDOWS)
        self.assertEqual(result["windows"]["dip"]["jointly_voiced"], 4)
        self.assertEqual(result["windows"]["dip"]["status"], "weak_joint_voicing")

    def test_ambiguity_abstains_even_with_five_good_anchors(self):
        left = [frame()] * 18
        left[7] = FramePitch("octave_ambiguous", 240, 120)
        result = summarize_pair(left, [frame()] * 18, identity(), WINDOWS)
        self.assertEqual(result["windows"]["dip"]["status"], "octave_ambiguous")
        self.assertNotIn("candidate_dip_semitones", result)

    def test_invalid_path_rejected(self):
        for path in (identity()[::-1], identity()[:2] + identity()[3:],
                     [(0, 0, float("nan"))]):
            with self.assertRaises(ValueError):
                summarize_pair([frame()] * 18, [frame()] * 18, path, WINDOWS)


if __name__ == "__main__":
    unittest.main()
