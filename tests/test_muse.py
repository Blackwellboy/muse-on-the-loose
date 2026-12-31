"""Offline checks: no card, no real downloads. Run: python3 -m unittest discover -s tests -v"""
import hashlib, http.server, io, os, re, sys, tarfile, tempfile, threading, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import muse


def card(total, arch=8.9, driver=580, free=None):
    return {"index": 0, "name": "card", "arch": arch, "total": total, "free": total if free is None else free, "driver": driver}


class Pick(unittest.TestCase):
    def test_each_card_gets_its_file(self):
        new = (2, 39)
        for total, arch, system, libc, want in [
                (16376, 8.9, "Linux", new, "IQ3_M"), (16303, 12.0, "Windows", new, "IQ3_M"),
                (24564, 8.9, "Linux", new, "Q4_K_M"), (24463, 12.0, "Linux", new, "Q4_K_M"),
                (32607, 12.0, "Linux", new, "fast"), (32607, 12.0, "Windows", new, "Q6_K"),
                (32607, 12.0, "Linux", (2, 35), "Q6_K"), (49140, 8.9, "Linux", new, "Q6_K")]:
            self.assertEqual(muse.pick(card(total, arch), system, libc), want, (total, arch, system))

    def test_small_card_is_told_why(self):
        with self.assertRaisesRegex(muse.Stop, "16 GB"):
            muse.pick(card(12282), "Linux", (2, 39))

    def test_old_driver_or_card_gets_cuda_12(self):
        self.assertEqual(muse.engine_for("Q4_K_M", card(24564, driver=550), "Linux")[2], "old")
        self.assertEqual(muse.engine_for("Q4_K_M", card(24576, arch=6.1), "Linux")[2], "old")
        self.assertEqual(muse.engine_for("Q4_K_M", card(24564), "Windows")[2], "new")

    def test_nvidia_smi_text(self):
        got = muse.read_cards("0, NVIDIA GeForce RTX 5090, 12.0, 32607, 31800, 610.88\nbroken line\n")
        self.assertEqual((len(got), got[0]["total"], got[0]["driver"]), (1, 32607, 610))


class Settings(unittest.TestCase):
    def cmd(self, size, c, pictures=False):
        p = muse.plan(size, c, pictures, muse.FULL)
        return " ".join(muse.command("exe", p, {f: Path(f) for f in p["files"]}, "127.0.0.1", 8004))

    def test_16gb_matches_the_tested_settings(self):
        c = self.cmd("IQ3_M", card(16376))
        self.assertIn("-ctk q4_0 -ctv q4_0", c); self.assertIn("-c 262144", c); self.assertNotIn("draft", c)

    def test_24gb_and_32gb_use_the_drafter(self):
        for size, total in (("Q4_K_M", 24564), ("Q6_K", 32607)):
            c = self.cmd(size, card(total))
            self.assertIn("-ctk q8_0 -ctv q8_0", c); self.assertIn("--spec-type draft-dflash2 --spec-draft-n-max 15", c)

    def test_pictures(self):
        c = self.cmd("Q4_K_M", card(24564), True)
        self.assertIn("--mmproj", c); self.assertNotIn("draft", c)
        c = self.cmd("Q4_K_M", card(32607), True)
        self.assertIn("--mmproj", c); self.assertIn("draft", c)
        with self.assertRaises(muse.Stop):
            self.cmd("IQ3_M", card(16376), True)

    def test_every_download_is_pinned(self):
        for i in list(muse.FILES.values()) + [i for v in muse.ENGINES.values() for i in v]:
            self.assertRegex(i["sha256"], r"^[0-9a-f]{64}$"); self.assertTrue(i["url"].startswith("https://")); self.assertGreater(i["size"], 0)


class Download(unittest.TestCase):
    data = os.urandom(300_000)

    def setUp(self):
        test = self
        self.cuts, self.ranges = 0, []

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/gone":
                    return self.send_error(404)
                r = self.headers.get("Range"); test.ranges.append(r)
                start = int(re.match(r"bytes=(\d+)-", r)[1]) if r else 0
                body = test.data[start:]
                self.send_response(206 if r else 200); self.send_header("Content-Length", str(len(body))); self.end_headers()
                if test.cuts:
                    test.cuts -= 1; self.wfile.write(body[:100_000]); self.wfile.flush(); self.connection.close(); return
                self.wfile.write(body)

            def log_message(self, *a): pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
        self.item = {"name": "f.bin", "size": len(self.data), "sha256": hashlib.sha256(self.data).hexdigest(),
                     "url": f"http://127.0.0.1:{self.srv.server_port}/f"}
        self.env = mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}); self.env.start()

    def tearDown(self):
        self.srv.shutdown(); self.srv.server_close(); self.tmp.cleanup(); self.env.stop()

    def test_lost_connection_goes_on_where_it_stopped(self):
        self.cuts = 1
        path = muse.fetch(self.item, self.dir, wait=0)
        self.assertEqual(path.read_bytes(), self.data); self.assertTrue(any(self.ranges))

    def test_second_run_downloads_nothing(self):
        muse.fetch(self.item, self.dir, wait=0); n = len(self.ranges)
        muse.fetch(self.item, self.dir, wait=0); self.assertEqual(len(self.ranges), n)

    def test_wrong_content_is_refused(self):
        with self.assertRaisesRegex(muse.Stop, "checksum"):
            muse.fetch(dict(self.item, sha256="0" * 64), self.dir, wait=0)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_changed_file_is_not_trusted_or_deleted(self):
        path = muse.fetch(self.item, self.dir, wait=0); path.write_bytes(b"x" * len(self.data)); os.utime(path, (1, 1))  # a change within the same clock tick would look unchanged
        with self.assertRaisesRegex(muse.Stop, "not the file"):
            muse.fetch(self.item, self.dir, wait=0)
        self.assertTrue(path.exists())

    def test_missing_page_stops_at_once(self):
        with self.assertRaisesRegex(muse.Stop, "404"):
            muse.fetch(dict(self.item, url=self.item["url"][:-1] + "gone"), self.dir, wait=0)


class Space(unittest.TestCase):
    def test_a_stopped_download_counts_only_what_is_left(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); c = card(16376); p = muse.plan("IQ3_M", c, False, muse.FULL); key = muse.engine_for("IQ3_M", c, "Linux")
            fresh = muse.space_needed(p, key, d)
            (d / "models").mkdir(); (d / "downloads").mkdir()
            with open(d / "models" / (muse.FILES["IQ3_M"]["name"] + ".part"), "wb") as f:
                f.truncate(10 ** 10)
            (d / "downloads" / muse.ENGINES[key][0]["name"]).touch()
            self.assertEqual(fresh - muse.space_needed(p, key, d), 10 ** 10 + muse.ENGINES[key][0]["size"])
            (d / "engine").mkdir(); (d / "engine" / ("-".join(key) + ".ready")).touch()
            self.assertEqual(muse.space_needed(p, key, d), muse.FILES["IQ3_M"]["size"] - 10 ** 10)


class MissingUv(unittest.TestCase):
    def test_is_reported_before_any_download(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(
                muse, find_cards=lambda: [card(32607, 12.0)], glibc=lambda: (2, 39), get_engine=mock.DEFAULT, fetch=mock.DEFAULT) as m, \
                mock.patch.object(muse.shutil, "which", lambda n: None), mock.patch.object(muse.platform, "system", lambda: "Linux"), \
                mock.patch.object(muse.shutil, "disk_usage", lambda p: mock.Mock(free=10**12)):
            self.assertEqual(muse.main(["--check", "--dir", d]), 0)
            with self.assertRaisesRegex(muse.Stop, "uv"):
                muse.main(["--dir", d])
            m["fetch"].assert_not_called(); m["get_engine"].assert_not_called()


class Unpack(unittest.TestCase):
    def test_paths_outside_the_folder_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / "out").mkdir()
            for name, link in (("../evil", None), ("l", "../../etc")):
                with tarfile.open(d / "a.tar.gz", "w:gz") as t:
                    m = tarfile.TarInfo(name)
                    if link: m.type, m.linkname = tarfile.SYMTYPE, link
                    t.addfile(m, None if link else io.BytesIO())
                with self.assertRaisesRegex(muse.Stop, "unsafe"):
                    muse.unpack(d / "a.tar.gz", d / "out")


if __name__ == "__main__":
    unittest.main()
