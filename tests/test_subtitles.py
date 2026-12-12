"""Регрессия глав MP4 при добавлении mov_text в длинную сцену."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from curio.film import with_subtitles


@unittest.skipUnless(shutil.which("ffmpeg"), "нужен ffmpeg")
class Subtitles(unittest.TestCase):
    def test_mp4_chapters(self):
        # В контейнере ffmpeg видит домашнюю папку, но не /tmp.
        with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:
            root = Path(tmp)
            meta, srt = root / "главы.ffmeta", root / "текст.srt"
            src, dst = root / "вход.mp4", root / "итог.mp4"
            meta.write_text(
                ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=39000\ntitle=Нощ\n"
                "[CHAPTER]\nTIMEBASE=1/1000\nSTART=39000\nEND=40000\ntitle=Утро\n"
            )
            srt.write_text("1\n00:00:39,040 --> 00:00:39,980\nЗдравей.\n")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=s=16x16:r=24:d=40",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=48000:d=40",
                    "-i",
                    meta,
                    "-map_chapters",
                    "2",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-c:a",
                    "aac",
                    src,
                ],
                check=True,
            )
            with_subtitles(src, srt, dst, language="bul")
            info = subprocess.check_output(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-i",
                    dst,
                    "-map",
                    "0:s:0",
                    "-f",
                    "srt",
                    "-",
                ],
                text=True,
                stderr=subprocess.STDOUT,
            )
            self.assertNotIn("chapter track not found", info)
            self.assertIn("start 39.000000, end 40.000000", info)
            self.assertIn("(bul): Subtitle:", info)
            self.assertIn("00:00:39,040 --> 00:00:39,980", info)
            self.assertIn("Здравей.", info)
