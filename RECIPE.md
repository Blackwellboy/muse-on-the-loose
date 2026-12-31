# How the files were made and tested

Measured on 31 December 2026 on one RTX 5090 at 450 W (driver 610.88, Ubuntu 24.04 under WSL).

## Files

| File | Bytes | sha256 |
|---|---|---|
| Muse-On-The-Loose-30B-IQ3_M.gguf | 12,818,297,248 | b00033505c968157dfecca3c460cb8b88686327fb06db3d6839838bd3832ad36 |
| Muse-On-The-Loose-30B-Q4_K_M.gguf | 16,935,316,128 | de5986f3d657ca3442583facd5a527bd97a93cfdeff29edb8038c4bd3c90296a |
| Muse-On-The-Loose-30B-Q6_K.gguf | 22,867,239,616 | 3e1949f1509790d06f6ab457d15bbd8c369ff2d0c886deae5c10f673b25528b4 |
| mmproj-Muse-On-The-Loose-30B-BF16.gguf | 3,852,786,816 | 27f537d7cdb4525afae4e00800558a24cf1f052a30207c1d0918a5c5e5318730 |
| Muse-On-The-Loose-30B-NVFP4.basalt | 19,307,681,188 | 16bf5122da3f632a7743cda56dd10dfac1ecfc3eb7bac8585e3c634e1347a66e |

All are on Hugging Face: [GGUF](https://huggingface.co/BlackwellBoy/Muse-On-The-Loose-30B-GGUF) and [Basalt](https://huggingface.co/BlackwellBoy/Muse-On-The-Loose-30B-Basalt). The drafter is [Meta's own file](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), unchanged.

## GGUF files

Made with llama.cpp b13563 from our 16-bit weights:

```
convert_hf_to_gguf.py MODEL --outtype bf16 --outfile BF16.gguf
convert_hf_to_gguf.py MODEL --mmproj --outtype bf16 --outfile mmproj-BF16.gguf
llama-quantize --imatrix imatrix.gguf BF16.gguf IQ3_M.gguf IQ3_M
llama-quantize --imatrix imatrix.gguf BF16.gguf Q4_K_M.gguf Q4_K_M
llama-quantize BF16.gguf Q6_K.gguf Q6_K
```

The importance matrix is [bartowski's](https://huggingface.co/bartowski/Muse-Glimmer-1.5-30B-GGUF), sha256 `f6d5aab757e3445c70fdf7f7cce2706ea73d90e8858927ec90a7fedef5b6d0a5`. Q6_K uses none.

**Don't build llama.cpp with CUDA 13.2.** A compiler bug makes small files write gibberish ([issue 21255](https://github.com/ggml-org/llama.cpp/issues/21255)).

## The Basalt file for the RTX 5090

Packed with Basalt 0.10.0's converter from a 4-bit NVFP4 checkpoint, with Meta's drafter inside, and served with Basalt 0.11.0:

```
tools/convert/convert.py --checkpoint CHECKPOINT --drafter DRAFTER --out PACK.basalt
```

It is not the same weights as the GGUF files. Squeezing all our changes into this format made some answers loop, so it keeps more of Meta's original weights.

## Quality

The same questions for every file: 200 maths, 400 knowledge and 89 sensitive ones. Low reasoning effort, one run each, so differences of a few questions are noise.

| | Maths, of 200 | Knowledge, of 400 | Sensitive answered, of 89 | Refused |
|---|---|---|---|---|
| Full model (16-bit) | 195 | 354 | 86 | 0 |
| Q6_K | 196 | 354 | 88 | 0 |
| Q4_K_M | 195 | 353 | 87 | 0 |
| IQ3_M | 194 | 356 | 89 | 0 |
| NVFP4 (Basalt) | 195 | 359 | 88 | 0 |

We kept a file only if it lost no more than 12 of the 600 and 5 of the 89 against the full model.

## 256K chats

Each file read 245,285 tokens, found three codes hidden at 12%, 55% and 90%, and answered a question that needed two lines far apart.

| Card | File | Chat memory | Left over | Time to read it all |
|---|---|---|---|---|
| 16 GB (simulated) | IQ3_M | q4_0 | 1.0 GB | 100 s |
| 24 GB (simulated) | Q4_K_M + drafter | q8_0 | 2.4 GB | 103 s |
| RTX 5090 | Q6_K + drafter | q8_0 | 6.0 GB | 118 s |
| RTX 5090 | NVFP4 (Basalt) | int8 | 11.6 GB | 54 s |

With q8_0, IQ3_M had only 0.2 GB left. Going to q4_0 cost it a net 1 of 300 questions.

## Speed

Tokens a second, one user, short chat:

| | Code | Stories | File edits |
|---|---|---|---|
| NVFP4 (Basalt) | 525 | 295 | 1,459 |
| Q4_K_M + drafter | 347 | 118 | 653 |
| Q6_K + drafter | 246 | 97 | 534 |
| IQ3_M | 88 | 87 | 85 |
