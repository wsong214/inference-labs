# inference-labs

Four independent inference experiments. Each project lives in its own directory, keeps its own dependencies, and is meant to be run from that directory. Use a separate virtualenv per project. There is no shared root `requirements.txt`.

GPU, Colab, and Modal paths stay inside each project. CPU unit tests can run without a GPU.

## Projects

**[KV Cache](kv-cache/README.md)** (`kv-cache`) compares eviction and INT8 KV storage at the same memory budget on Qwen2.5-0.5B-Instruct. Run Colab, local, or Modal commands from `kv-cache`.

**[LLM Serving](llm-serving/README.md)** (`llm-serving`) measures noisy-neighbor tail latency with vLLM on a Colab or local T4. Reproduction uses the zip assets on the [LLM Serving releases](https://github.com/wsong214/inference-labs/releases). Run commands from `llm-serving`.

**[Quantization](quantization/README.md)** (`quantization`) asks which layers cause the quality drop after 4-bit quantization and whether keeping about 10% of weights in the original precision buys that quality back. Run Colab, local, or Modal commands from `quantization`.

**[Speculative Decoding](speculative-decoding/README.md)** (`speculative-decoding`) measures when a draft model makes greedy decoding faster, and when rejected draft tokens make it slower. Run Colab, local, or Modal commands from `speculative-decoding`.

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

cd ../agent-eval
python -m pip install -r requirements.txt
PYTHONPATH=. python -m pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
