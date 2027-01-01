"""Pinned shapes from the Lab 2 proposal."""

CORRECTNESS_LENGTHS = (1, 2, 7, 64, 65, 127, 128, 1024, 4096, 8160)
BENCH_LENGTHS = (64, 256, 1024, 4096, 8160)
SHORT_GRAPH_LENGTHS = (1, 16, 64)
AUTOTUNE_LENGTHS = (64, 256, 1024, 8160)

QWEN_05B = {"hq": 14, "hkv": 2, "dim": 64, "gqa_group": 7, "layers": 24}
QWEN_7B_LIKE = {"hq": 28, "hkv": 4, "dim": 128, "gqa_group": 7, "layers": 0}

E2E_PROMPTS = (4064, 8160)
E2E_DECODE_STEPS = 32

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

# Local planning rate: L40S $1.99/h + 4 cores + 32 GiB.
SERVING_GPU = "L40S"
L40S_ALL_IN_USD_PER_HOUR = 2.44
L4_ALL_IN_USD_PER_HOUR = L40S_ALL_IN_USD_PER_HOUR  # older imports still use this name
