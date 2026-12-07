from decimal import Decimal
import unittest
from tools.s1_v39_seoul_metadata import norm, orthographic_intervals, summary


def tier(a="-0", b="3.6", c="3.6", d="7.0", count=2):
    return f'''item [1]:
        name = "utt.prono."
        intervals: size = 0
    item [2]:
        name = "utt.ortho."
        intervals: size = {count}
        intervals [1]:
            xmin = {a}
            xmax = {b}
            text = "오늘은 날이 맑다"
        intervals [2]:
            xmin = {c}
            xmax = {d}
            text = "가나다 ""라마"""
'''


class Metadata(unittest.TestCase):
    def test_read_phrases_not_phonetic_tier(self):
        out=list(orthographic_intervals(tier()))
        self.assertEqual(out[0],(Decimal(0),Decimal("3.6"),"오늘은 날이 맑다"))
        self.assertEqual(out[1][2],'가나다 "라마"')
        self.assertEqual(norm(out[1][2]),"가나다라마")

    def test_overlapping_or_truncated_annotation_rejected(self):
        with self.assertRaises(ValueError):
            list(orthographic_intervals(tier(c="3.59")))
        with self.assertRaises(ValueError):
            list(orthographic_intervals(tier(count=3)))

    def test_aggregate_requires_distinct_parts_and_text(self):
        r=lambda part,n,s:dict(speaker="s",part=part,norm=n,seconds=s)
        a,b,c=r(1,"가나다",3.4),r(2,"라마바",3.7),r(3,"사아자",2.0)
        self.assertEqual(summary([a,b,c],{})["metadata_speakers_with_disjoint_block_triples"],1)
        self.assertEqual(summary([a,b,dict(c,part=2)],{})["metadata_speakers_with_disjoint_block_triples"],0)
        self.assertEqual(summary([a,b,dict(c,norm=b["norm"])],{})["metadata_speakers_with_disjoint_block_triples"],0)
