# Muse on the Loose 30B

An uncensored Muse Glimmer 1.5 30B that holds a 256K chat on a 16 GB, 24 GB or 32 GB NVIDIA card. This script picks the right file for your card, downloads it, checks it and starts it.

Linux or WSL:

```
curl -fsSLO https://raw.githubusercontent.com/Blackwellboy/muse-on-the-loose/main/muse.py
python3 muse.py
```

Windows, in PowerShell or the command prompt:

```
curl.exe -fsSLO https://raw.githubusercontent.com/Blackwellboy/muse-on-the-loose/main/muse.py
python muse.py
```

You then have an OpenAI-compatible server at `http://127.0.0.1:8004/v1`. Run the same command again to start it next time.

## What you get

| Your card | File | Engine | Card memory left with a 256K chat | Code, tokens a second on an RTX 5090 |
|---|---|---|---|---|
| 16 GB | IQ3_M, 12.8 GB | llama.cpp | 1.0 GB | 88 |
| 24 GB | Q4_K_M, 16.9 GB | llama.cpp with Meta's drafter | 2.4 GB | 347 |
| RTX 5090, Linux or WSL | NVFP4, 19.3 GB | Basalt | 11.6 GB | 525 |
| 32 GB, other cases | Q6_K, 22.9 GB | llama.cpp with Meta's drafter | 6.0 GB | 246 |

All were tested on one RTX 5090. The 16 and 24 GB cards were simulated by limiting its memory, with 1 GB kept free for the desktop, so a real smaller card should fit the same but write slower. We have not run the script on a real 16 or 24 GB card, or with the engine build it picks for older drivers. [RECIPE.md](RECIPE.md) has the quality results, how the files were made and how we tested them.

## Options

| | |
|---|---|
| `--check` | show the plan and stop |
| `--size Q4_K_M` | choose the file: `IQ3_M`, `Q4_K_M`, `Q6_K` or `fast` |
| `--ctx 131072` | shorter chat, less memory |
| `--pictures` | also load the picture file (llama.cpp versions; about 4 GB more). The fast version always reads pictures |
| `--dir D:\muse` | put everything somewhere else |
| `--no-start` | download and check only |

`python3 muse.py --help` lists the rest.

## What it needs

- 64-bit Linux or Windows, Python 3.9 or newer, an NVIDIA driver, and 16 to 32 GB of free disk space.
- The fast version also needs an RTX 50 series card, driver 580, Ubuntu 24.04 or newer (glibc 2.38) and [uv](https://docs.astral.sh/uv/).
- Every download is checked against a fixed checksum. Everything stays in one folder, and drivers are never touched. To remove it, delete `muse-on-the-loose` in your home folder.

## Good to know

- "Uncensored" means few refusals. It doesn't mean the answers are right or safe. You are responsible for what you do with it. Meta's usage policy for Muse Glimmer still applies.
- The server only listens on your own computer unless you change `--host`. It has no password.

## Credits

- [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): Muse Glimmer 1.5 30B and its DFlash-2 drafter, Apache 2.0
- [Spellbreaker](https://github.com/benthecarman/spellbreaker): the uncensoring method we trained with
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Basalt](https://github.com/jesdga95/basalt): the engines, MIT
- [bartowski](https://huggingface.co/bartowski/Muse-Glimmer-1.5-30B-GGUF): the importance matrix for the smaller sizes

The script is Apache 2.0. Meta did not make or approve this version.
