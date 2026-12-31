#!/usr/bin/env python3
"""Muse on the Loose 30B: picks the right file for your NVIDIA card, downloads it, checks it and starts it.

    python3 muse.py            pick, download, check and start
    python3 muse.py --check    only show what it would do
    python3 muse.py --help     every option

Needs Python 3.9 or newer and an NVIDIA driver. It installs nothing outside its own folder and never touches drivers.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HF = "https://huggingface.co"
GGUF_REPO, GGUF_REV = "BlackwellBoy/Muse-On-The-Loose-30B-GGUF", "afc6f2e780effa77dc4afae5f6a4c3cb0109fd97"
BASALT_REPO, BASALT_REV = "BlackwellBoy/Muse-On-The-Loose-30B-Basalt", "943278618e312679f275a86ecf6855c914f93d16"
NAME = "Muse-On-The-Loose-30B-"


def ours(name, size, sha, repo=GGUF_REPO, rev=None):
    return {"name": name, "size": size, "sha256": sha, "url": f"{HF}/{repo}/resolve/{rev or GGUF_REV}/{name}"}


FILES = {
    "IQ3_M": ours(NAME + "IQ3_M.gguf", 12818297248, "b00033505c968157dfecca3c460cb8b88686327fb06db3d6839838bd3832ad36"),
    "Q4_K_M": ours(NAME + "Q4_K_M.gguf", 16935316128, "de5986f3d657ca3442583facd5a527bd97a93cfdeff29edb8038c4bd3c90296a"),
    "Q6_K": ours(NAME + "Q6_K.gguf", 22867239616, "3e1949f1509790d06f6ab457d15bbd8c369ff2d0c886deae5c10f673b25528b4"),
    "pictures": ours("mmproj-" + NAME + "BF16.gguf", 3852786816, "27f537d7cdb4525afae4e00800558a24cf1f052a30207c1d0918a5c5e5318730"),
    "fast": ours(NAME + "NVFP4.basalt", 19307681188, "16bf5122da3f632a7743cda56dd10dfac1ecfc3eb7bac8585e3c634e1347a66e", BASALT_REPO, BASALT_REV),
    "drafter": {
        "name": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "size": 1883980192,
        "sha256": "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
        "url": f"{HF}/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    },
}

_LC = "https://github.com/ggml-org/llama.cpp/releases/download/b13563/"
_BA = "https://github.com/jesdga95/basalt/releases/download/v0.11.0/"


def _e(base, name, size, sha):
    return {"name": name, "size": size, "sha256": sha, "url": base + name}


# Engine downloads: official release files, pinned by checksum.
ENGINES = {
    ("llama", "Linux", "new"): [
        _e(_LC, "llama-b13563-bin-ubuntu-cuda-13.5-x64.tar.gz", 237700267, "622483c95b4dd93e32c9fbacf691131d3c3f3cf86b4337ae7e74693cd6c34d54"),
        _e(_LC, "cudart-llama-b13563-bin-ubuntu-cuda-13.5-x64.tar.gz", 444080217, "7557b2dfba857430c3b22bd8a3a2cd9da4f874c72f536524462574890ab8f7b3")],
    ("llama", "Linux", "old"): [
        _e(_LC, "llama-b13563-bin-ubuntu-cuda-12.8-x64.tar.gz", 253952198, "4cada19ad00334dae2d44bc47395f12b933139fc7a578421184d7f4891cd6de4"),
        _e(_LC, "cudart-llama-b13563-bin-ubuntu-cuda-12.8-x64.tar.gz", 594379626, "962a049891b9b38b7bf317c97f482b15f5558b78b49d680073bbde8699d7ab56")],
    ("llama", "Windows", "new"): [
        _e(_LC, "llama-b13563-bin-win-cuda-13.5-x64.zip", 239734880, "4dcf5da98364d86b1debef13b1e6746db87aba67551207820f0684aeeb468c2f"),
        _e(_LC, "cudart-llama-bin-win-cuda-13.5-x64.zip", 426314199, "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba")],
    ("llama", "Windows", "old"): [
        _e(_LC, "llama-b13563-bin-win-cuda-12.4-x64.zip", 407622859, "dced4fab3ebf0da06bf015412d7ea37efcfb0df32b9a00b2b3dc352cca8ae90d"),
        _e(_LC, "cudart-llama-bin-win-cuda-12.4-x64.zip", 391443627, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6")],
    ("basalt", "Linux", "new"): [
        _e(_BA, "basalt-v0.11.0-linux-x64.tar.gz", 111094181, "393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc"),
        # Basalt needs cuBLAS 13 and does not bring it. This package has it, so nobody has to install the CUDA toolkit.
        _e(_LC, "cudart-llama-b13563-bin-ubuntu-cuda-13.5-x64.tar.gz", 444080217, "7557b2dfba857430c3b22bd8a3a2cd9da4f874c72f536524462574890ab8f7b3")],
}

FULL = 262144
UV_HINT = "which the fast version needs. Install it from https://docs.astral.sh/uv/ or use --size Q6_K."
# need = free card memory in MiB for a 256K chat: what we measured in use, plus a little.
SIZES = {
    "IQ3_M": {"for": "16 GB cards", "need": 14100, "kv": "q4_0", "drafter": False},
    "Q4_K_M": {"for": "24 GB cards", "need": 21200, "kv": "q8_0", "drafter": True},
    "Q6_K": {"for": "32 GB cards, best quality with llama.cpp", "need": 26500, "kv": "q8_0", "drafter": True},
    "fast": {"for": "RTX 5090 on Linux or WSL, fastest", "need": 20900, "kv": "int8", "drafter": False},
}


class Stop(Exception):
    """A problem the person can fix; printed without a traceback."""


def say(text):
    print(f"\n==> {text}", flush=True)


def read_cards(text):
    cards = []
    for line in text.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) != 6:
            continue
        try:
            cards.append({"index": int(p[0]), "name": p[1], "arch": float(p[2]), "total": int(p[3]),
                          "free": int(p[4]), "driver": int(p[5].split(".")[0])})
        except ValueError:
            continue
    return cards


def find_cards():
    smi = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").exists() else None)
    if not smi:
        raise Stop("nvidia-smi not found. Install the NVIDIA driver first; this script never touches drivers.")
    out = subprocess.run([smi, "--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
    cards = read_cards(out.stdout) if out.returncode == 0 else []
    if not cards:
        raise Stop("nvidia-smi found no usable card: " + (out.stderr or out.stdout).strip())
    return cards


def glibc():
    name, version = platform.libc_ver()
    try:
        return tuple(int(x) for x in version.split(".")[:2]) if name == "glibc" else (0, 0)
    except ValueError:
        return (0, 0)


def fast_ok(card, system, libc):
    """Basalt 0.11.0 needs a Blackwell card, driver 580 and glibc 2.38. We tested it on Linux only."""
    return system == "Linux" and card["arch"] >= 12.0 and card["driver"] >= 580 and libc >= (2, 38)


def pick(card, system, libc):
    if card["total"] >= 31500:
        return "fast" if fast_ok(card, system, libc) else "Q6_K"
    if card["total"] >= 23500:
        return "Q4_K_M"
    if card["total"] >= 15500:
        return "IQ3_M"
    raise Stop(f"{card['name']} has {card['total'] / 1024:.0f} GB. The smallest file here needs a 16 GB card for a 256K chat.")


def engine_for(size, card, system):
    if size == "fast":
        return ("basalt", system, "new")
    # CUDA 13 dropped cards older than the RTX 20 series and needs driver 580.
    return ("llama", system, "new" if card["driver"] >= 580 and card["arch"] >= 7.5 else "old")


def plan(size, card, pictures, ctx):
    """Files and settings for one start. Pictures cost about 4 GB more with llama.cpp."""
    s, notes = SIZES[size], []
    drafter, need = s["drafter"], s["need"]
    files = [size]
    if pictures and size != "fast":
        if size == "IQ3_M":
            raise Stop("Pictures need about 4 GB more than a 16 GB card has left. Use --size Q4_K_M on a bigger card.")
        files.append("pictures")
        need += 4000
        if card["total"] < need + 1000 and drafter:
            drafter, need = False, need - 2300
            notes.append("Drafter off, to make room for pictures. Text will come out slower.")
    if drafter:
        files.append("drafter")
    if ctx < FULL:
        notes.append(f"Shorter chat: {ctx} tokens.")
    return {"size": size, "files": files, "drafter": drafter, "kv": s["kv"], "need": need, "ctx": ctx, "notes": notes}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_checked(path, item):
    """True if this exact file passed its checksum before and has not changed since."""
    mark = path.with_name(path.name + ".checked")
    try:
        st = path.stat()
        return mark.read_text() == f"{item['sha256']} {st.st_size} {st.st_mtime_ns}"
    except OSError:
        return False


def mark_checked(path, item):
    st = path.stat()
    path.with_name(path.name + ".checked").write_text(f"{item['sha256']} {st.st_size} {st.st_mtime_ns}")


def fetch(item, folder, tries=8, wait=3):
    """Download with resume, then check size and sha256. Only a checked file gets its final name."""
    folder.mkdir(parents=True, exist_ok=True)
    path, part = folder / item["name"], folder / (item["name"] + ".part")
    if is_checked(path, item):
        print(f"{item['name']}: already here")
        return path
    if path.exists():
        print(f"{item['name']}: checking the copy you have", flush=True)
        if path.stat().st_size == item["size"] and sha256(path) == item["sha256"]:
            mark_checked(path, item)
            return path
        raise Stop(f"{path} is not the file we expect. Move it away and run this again.")
    failed = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= item["size"]:
            break
        try:
            req = urllib.request.Request(item["url"], headers={"User-Agent": "muse-installer"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                done, shown = f.tell(), 0.0
                while True:
                    block = r.read(4 << 20)
                    if not block:
                        break
                    f.write(block)
                    done += len(block)
                    if time.time() - shown > 1:
                        shown = time.time()
                        print(f"\r{item['name']}: {done / 1e9:.1f} of {item['size'] / 1e9:.1f} GB ", end="", flush=True)
            print()
            if part.stat().st_size > have:
                failed = 0
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise Stop(f"{item['url']} answered {e.code}. The file may have moved; get the newest muse.py.")
            print(f"\nThe server answered {e.code}, trying again")
        except (OSError, urllib.error.URLError) as e:
            print(f"\nConnection lost ({e}), going on where it stopped")
        if part.exists() and part.stat().st_size >= item["size"]:
            break
        failed += 1
        if failed >= tries:
            raise Stop("The download keeps failing. Run this again later; it goes on where it stopped.")
        time.sleep(wait)
    print(f"{item['name']}: checking", flush=True)
    if part.stat().st_size != item["size"] or sha256(part) != item["sha256"]:
        part.unlink()
        raise Stop(f"{item['name']} did not match its checksum, so it was deleted. Run this again.")
    os.replace(part, path)
    mark_checked(path, item)
    return path


def unpack(archive, folder):
    """Unpack, refusing any entry that would land outside the folder."""
    root = folder.resolve()

    def inside(name):
        target = (root / name).resolve()
        if target != root and root not in target.parents:
            raise Stop(f"{archive.name} holds an unsafe path: {name}")

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                inside(n)
            z.extractall(folder)
        return
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            inside(m.name)
            if m.issym():
                inside(str(Path(m.name).parent / m.linkname))
            elif m.islnk():
                inside(m.linkname)
            elif not (m.isfile() or m.isdir()):
                raise Stop(f"{archive.name} holds a special file: {m.name}")
        t.extractall(folder, **({"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}))


def space_needed(p, key, base):
    """Bytes still to write, not counting what an earlier run left behind."""
    def left(item, folder):
        if (folder / item["name"]).exists():
            return 0
        part = folder / (item["name"] + ".part")
        return max(0, item["size"] - (part.stat().st_size if part.exists() else 0))

    total = sum(left(FILES[f], base / "models") for f in p["files"])
    if not (base / "engine" / ("-".join(key) + ".ready")).exists():
        total += sum(left(i, base / "downloads") + 3 * i["size"] for i in ENGINES[key])  # unpacked it is up to 3 times as big
    return total


def get_engine(key, base):
    home, ready = base / "engine" / "-".join(key), base / "engine" / ("-".join(key) + ".ready")
    exe = {"llama": "llama-server", "basalt": "basalt"}[key[0]] + (".exe" if key[1] == "Windows" else "")
    if not ready.exists():
        if home.exists():
            shutil.rmtree(home)  # a half-finished unpack of ours
        home.mkdir(parents=True)
        for item in ENGINES[key]:
            unpack(fetch(item, base / "downloads"), home)
    found = sorted((p for p in home.rglob(exe) if p.is_file()), key=lambda p: len(p.parts))
    if not found:
        raise Stop(f"{exe} is missing in {home}. Delete that folder and run this again.")
    if key[0] == "basalt" and not ready.exists():
        uv = shutil.which("uv")
        if not uv:
            raise Stop("uv is missing; " + UV_HINT)
        say("Setting up Basalt's Python parts")
        if subprocess.run([uv, "sync"], cwd=found[0].parent.parent).returncode:
            raise Stop("uv sync failed; see the lines above. You can use --size Q6_K instead.")
    ready.write_text("ok")
    return found[0]


def engine_env(home):
    """The engine's libraries sit in its own folder, possibly in more than one place."""
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if platform.system() == "Linux":
        dirs = sorted({str(p.parent) for p in home.rglob("*.so*")})
        env["LD_LIBRARY_PATH"] = ":".join(dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    else:
        env["PATH"] = os.pathsep.join(sorted({str(p.parent) for p in home.rglob("*.dll")}) + [env.get("PATH", "")])
    return env


def command(exe, p, paths, host, port):
    if p["size"] == "fast":
        return [str(exe), "serve", str(paths["fast"]), "--alias", "muse-on-the-loose", "--host", host, "--port", str(port), "--kv", "int8",
                "--vision", "dynamic", "--health-loading", "503", "--max-context", str(p["ctx"]), "--max-running", "1"]
    cmd = [str(exe), "-m", str(paths[p["size"]]), "--alias", "muse-on-the-loose", "--host", host, "--port", str(port),
           "-ngl", "999", "-fa", "on", "-ctk", p["kv"], "-ctv", p["kv"], "--jinja", "-c", str(p["ctx"]), "--parallel", "1"]
    if p["drafter"]:
        cmd += ["--model-draft", str(paths["drafter"]), "-ngld", "999", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15"]
    if "pictures" in paths:
        cmd += ["--mmproj", str(paths["pictures"])]
    return cmd


def ask(url, body=None, timeout=5):
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    # No proxy: this only ever talks to the server on this machine.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.load(r)


def wait_and_try(proc, base_url, limit):
    end = time.time() + limit
    while True:
        if proc.poll() is not None:
            raise Stop("The server stopped while loading; its last lines are above. Often another program is using the card.")
        try:
            ask(base_url + "/health")
            model = ask(base_url + "/v1/models")["data"][0]["id"]
            break
        except (OSError, ValueError, KeyError, IndexError):
            if time.time() > end:
                raise Stop(f"The server was not ready after {limit} seconds.")
            time.sleep(1)
    r = ask(base_url + "/v1/chat/completions", {
        "model": model, "max_tokens": 2000, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}]}, 300)
    answer = (r["choices"][0]["message"].get("content") or "").strip()
    if "42" not in answer:
        raise Stop(f"The server runs but its test answer was wrong: {answer[:200]!r}. Please report this.")
    return model


def main(argv=None):
    a = argparse.ArgumentParser(description="Muse on the Loose 30B: pick, download, check and start.")
    a.add_argument("--size", choices=SIZES, help="choose the file yourself")
    a.add_argument("--gpu", type=int, help="card number from nvidia-smi (default: the one with the most memory)")
    a.add_argument("--ctx", type=int, default=FULL, help="longest chat in tokens (default 262144)")
    a.add_argument("--pictures", action="store_true", help="also load the picture file (the fast version always reads pictures)")
    a.add_argument("--dir", type=Path, default=Path.home() / "muse-on-the-loose", help="where everything goes")
    a.add_argument("--host", default="127.0.0.1", help="default: only this computer can reach it")
    a.add_argument("--port", type=int, default=8004)
    a.add_argument("--check", action="store_true", help="show the plan and stop")
    a.add_argument("--no-start", action="store_true", help="download and check, but don't start")
    a.add_argument("--force", action="store_true", help="start even if the card looks too full")
    o = a.parse_args(argv)
    system = platform.system()
    if system not in ("Linux", "Windows") or platform.machine().lower() not in ("x86_64", "amd64"):
        raise Stop("This works on 64-bit Linux and Windows PCs with an NVIDIA card.")
    if not 4096 <= o.ctx <= FULL:
        raise Stop("--ctx must be between 4096 and 262144.")
    cards = find_cards()
    card = next((c for c in cards if c["index"] == o.gpu), None) if o.gpu is not None else max(cards, key=lambda c: c["total"])
    if not card:
        raise Stop(f"No card number {o.gpu}.")
    size = o.size or pick(card, system, glibc())
    if size == "fast" and not fast_ok(card, system, glibc()):
        raise Stop("The fast version needs Linux or WSL, an RTX 50 series card, driver 580 and glibc 2.38 (Ubuntu 24.04).")
    no_uv = size == "fast" and not shutil.which("uv")
    p = plan(size, card, o.pictures, o.ctx)
    key = engine_for(size, card, system)
    base = o.dir.expanduser().resolve()

    say(f"{card['name']}, {card['total'] / 1024:.0f} GB, driver {card['driver']}")
    print(f"File:    {FILES[size]['name']} ({SIZES[size]['for']})")
    print(f"Engine:  {'Basalt 0.11.0' if key[0] == 'basalt' else 'llama.cpp b13563'}")
    print(f"Chat:    up to {p['ctx']} tokens")
    print(f"Folder:  {base}")
    for n in p["notes"]:
        print(n)
    models = base / "models"
    need_gb = space_needed(p, key, base) / 1e9
    where = base
    while not where.exists():
        where = where.parent
    free_gb = shutil.disk_usage(where).free / 1e9
    print(f"Disk:    needs up to {need_gb:.0f} GB more, {free_gb:.0f} GB free")
    full = p["ctx"] == FULL and card["free"] < p["need"]
    if full:
        print(f"Card:    {card['free'] / 1024:.1f} GB free, but this needs about {p['need'] / 1024:.1f} GB")
    if no_uv:
        print("Missing: uv, " + UV_HINT)
    if o.check:
        return 0
    if no_uv:
        raise Stop("uv is missing; " + UV_HINT)
    if need_gb + 2 > free_gb:
        raise Stop("Not enough disk space. Use --dir to choose another drive.")

    say("Downloading and checking")
    exe = get_engine(key, base)
    paths = {f: fetch(FILES[f], models) for f in p["files"]}
    cmd = command(exe, p, paths, o.host, o.port)
    if o.no_start:
        say("Ready. Start it by running this script again without --no-start.")
        return 0
    if full and not o.force:
        raise Stop("Close other programs that use the card, or pick a shorter chat such as --ctx 131072. --force tries anyway.")

    say("Starting")
    env = engine_env(base / "engine" / "-".join(key))
    env["CUDA_VISIBLE_DEVICES"] = str(card["index"])
    proc = subprocess.Popen(cmd, env=env, cwd=exe.parent.parent if key[0] == "basalt" else None)
    try:
        url = f"http://{'127.0.0.1' if o.host == '0.0.0.0' else o.host}:{o.port}"
        model = wait_and_try(proc, url, 900)
        say(f"Muse is ready and answered a test question.\n    Address: {url}/v1   Model name: {model}\n    Press Ctrl+C to stop it.")
        return proc.wait()
    except KeyboardInterrupt:
        # Ctrl+C reached the server too: let it finish on its own before pushing.
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Stop as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
