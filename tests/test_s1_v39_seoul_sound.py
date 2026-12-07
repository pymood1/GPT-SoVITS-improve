import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from zipfile import ZipFile

from tools.s1_v39_seoul_sound import catalog, inner_zip


def fixture(member='sound-flac.zip', leaves=None):
    zraw=io.BytesIO()
    with ZipFile(zraw,'w') as z:
        for p in leaves or ('flac/s01m16f1.flac','flac/s11m26m1.FLAC'):
            z.writestr(p,b'fixture')
    info=tarfile.TarInfo(member)
    info.size=len(zraw.getbuffer())
    return info,zraw


class Archive(unittest.TestCase):
    def exercise(self, info, zraw, action):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"source.tgz"
            zraw.seek(0)
            with tarfile.open(p,'w:gz') as t:
                t.addfile(info,zraw)
            with inner_zip(p) as z:
                return action(z)

    def test_container_and_adult_only(self):
        allowed, counts=self.exercise(*fixture(),catalog)
        self.assertEqual(list(allowed),['s11m26m1'])
        self.assertEqual(counts,dict(recording_blocks=2,adult_recording_blocks=1,
                                     adult_speakers=1,younger_speakers_excluded=1))

    def test_rejects_member_path_and_duplicate_leaves(self):
        for names in (('../s11m26m1.flac',),('one/s11m26m1.flac','two/s11m26m1.flac')):
            with self.assertRaises(ValueError):
                self.exercise(*fixture(leaves=names),catalog)
        with self.assertRaises(ValueError):
            self.exercise(*fixture(member='not-speech.zip'),catalog)

    def test_range_invariants(self):
        from types import SimpleNamespace
        from tools.s1_v39_fetch_sound import check_headers, ranges
        correct={"ETag":'"pin"', "Content-Range":"bytes 2-5/11", "Content-Length":"4"}
        check_headers(SimpleNamespace(status=206,headers=correct),2,5,total=11,etag='"pin"')
        with self.assertRaises(ValueError):
            check_headers(SimpleNamespace(status=200,headers=correct),2,5,total=11,etag='"pin"')
        self.assertEqual(ranges(11,4,2),[(2,5),(6,9),(10,10)])
