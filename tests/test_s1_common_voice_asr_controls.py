import io
import unittest

import numpy as np
import soundfile as sf

from tools.s1_common_voice_asr_controls import select, summarize


class HumanControlTest(unittest.TestCase):
    def test_selection_is_order_independent_and_balanced(self):
        rows = [dict(id=f"common_voice_{i}", duration=4 if i < 20 else 10)
                for i in range(40)]
        self.assertEqual(select(rows), select(rows[::-1]))
        self.assertEqual([band for band, _ in select(rows)].count("short"), 12)
        with self.assertRaises(ValueError):
            select(rows[:12])

    def test_score_both_references_and_count_blank(self):
        stream = io.BytesIO()
        sf.write(stream, np.full(500, 0.1, dtype="float32"), 16000, format="WAV")
        rows = [("short", dict(audio={"bytes": stream.getvalue()},
                                text_tn="열두 시", text_itn="12시"))]
        result = summarize(rows, lambda _: "12시")
        self.assertEqual(result["all"]["written_edits"], 0)
        self.assertEqual(result["all"]["spoken_edits"], 2)
        blank = summarize(rows, lambda _: "")
        self.assertEqual(blank["short"]["empty"], 1)
        self.assertEqual(blank["short"]["spoken_micro_cer_pct"], 100)
