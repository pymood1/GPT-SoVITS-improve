from pathlib import Path
import unittest

from tools.kaggle_s1_paired_v33 import SEOUL_PROFILE, STAGE_PROFILE, TAG_PROFILE, worker_command
from tools.s1_pilot_registry import validate


class TestTagRoute(unittest.TestCase):
    def test_only_tag_route_selects_flag_and_pins_parent(self):
        for profile, flag in [(SEOUL_PROFILE,"seoul"),(STAGE_PROFILE,"--stage-probe"),
                              (TAG_PROFILE,"--tag-probe")]:
            self.assertEqual(Path(worker_command(profile,"a","b","c")[-1]).name,flag)
        r=dict(profile=TAG_PROFILE,code_sha="a"*40,source_kernel="pymood1/gpt-sovits-s1-next-46582762591")
        self.assertEqual(validate(r,"a"*40),(False,False))
        with self.assertRaises(ValueError):
            validate(r,"b"*40)
