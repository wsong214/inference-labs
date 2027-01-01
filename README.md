# inference-labs

Independent inference experiments. Each project lives in its own directory, keeps its own dependencies, and is meant to be run from that directory. Use a separate virtualenv per project. There is no shared root `requirements.txt`.

GPU, Colab, and Modal paths stay inside each project. CPU unit tests can run without a GPU.

## Projects

**[Calibration Transfer](calibration-transfer/README.md)** (`calibration-transfer`) tests whether a new checkpoint can reuse quantization state fitted on an earlier one. Run the offline synthetic experiment from `calibration-transfer`.

**[KV Cache](kv-cache/README.md)** (`kv-cache`) compares eviction and INT8 KV storage at the same memory budget on Qwen2.5-0.5B-Instruct. Run Colab, local, or Modal commands from `kv-cache`.

**[LLM Serving](llm-serving/README.md)** (`llm-serving`) measures noisy-neighbor tail latency with vLLM on a Colab or local T4. Reproduction uses the zip assets on the [LLM Serving releases](https://github.com/wsong214/inference-labs/releases). Run commands from `llm-serving`.

**[Quantization](quantization/README.md)** (`quantization`) asks which layers cause the quality drop after 4-bit quantization and whether keeping about 10% of weights in the original precision buys that quality back. Run Colab, local, or Modal commands from `quantization`.

**[Speculative Decoding](speculative-decoding/README.md)** (`speculative-decoding`) measures when a draft model makes greedy decoding faster, and when rejected draft tokens make it slower. Run Colab, local, or Modal commands from `speculative-decoding`.

**[Lab 1 Serving](lab1-serving/README.md)** (`lab1-serving`) sweeps Qwen2.5-7B-Instruct BF16, FP8, and AWQ on one L40S, with prefix cache, a GSM8K/MMLU quality gate, and a short SGLang slice. Run commands from `lab1-serving`. GPU numbers are unmeasured until a Modal run finishes.

**[INT8 KV Kernels](int8-kv-kernels/README.md)** (`int8-kv-kernels`) asks whether a Triton decode kernel can keep INT8 KV in registers instead of rewriting the cache as FP16. CPU tests run from `int8-kv-kernels`. L40S numbers from 31 Dec 2026 are in `int8-kv-kernels/writeup.md`.

**[Lab 3 post-training](post-training/README.md)** (`post-training`) asks whether DPO after a short LoRA SFT run on Qwen2.5-7B improves instruction following and reasoning, or mainly changes length and polish. Run CPU prep and Modal commands from `post-training`.

**[Lab 4 Agent Eval](agent-eval/README.md)** (`agent-eval`) measures whether verifier-plus-retry beats a compute-matched tool agent on a frozen 168-task suite. CPU tests run from `agent-eval`; GPU eval is a Modal L40S job.

## Tests

From each project directory:

```sh
cd kv-cache
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

cd ../llm-serving
python -m pip install -r requirements-test.txt
python -m pytest -q

cd ../quantization
python -m pip install -r requirements.txt pytest
pytest -q lab/tests

cd ../speculative-decoding
python -m pip install -r requirements.txt
python -m unittest tests.test_offline

cd ../calibration-transfer
python -m pip install -r requirements-test.txt
python -m pytest -q

cd ../lab1-serving
python -m pip install -r requirements-test.txt
python -m pytest -q

cd ../int8-kv-kernels
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.51.3 numpy
PYTHONPATH=src python -m unittest discover -s tests -v

cd ../post-training
python -m pip install -r requirements.txt
python -m unittest tests.test_offline -v

cd ../agent-eval
python -m pip install -r requirements.txt
PYTHONPATH=. python -m pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
