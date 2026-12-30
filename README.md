# inference-labs

Four independent inference experiments. Each project lives in its own directory, keeps its own dependencies, and is meant to be run from that directory. Use a separate virtualenv per project. There is no shared root `requirements.txt`.

GPU, Colab, and Modal paths stay inside each project. CPU unit tests can run without a GPU.

## Projects

**[KV Cache](labs/kv-cache/README.md)** (`labs/kv-cache`) compares eviction and INT8 KV storage at the same memory budget on Qwen2.5-0.5B-Instruct. Run Colab, local, or Modal commands from `labs/kv-cache`.

**[LLM Serving](labs/llm-serving/README.md)** (`labs/llm-serving`) measures noisy-neighbor tail latency with vLLM on a Colab or local T4. Reproduction still uses the zip assets on the original [llm-serving-lab releases](https://github.com/wsong214/llm-serving-lab/releases). Run commands from `labs/llm-serving`.

**[Quantization](labs/quantization/README.md)** (`labs/quantization`) asks which layers cause the quality drop after 4-bit quantization and whether keeping about 10% of weights in the original precision buys that quality back. Run Colab, local, or Modal commands from `labs/quantization`.

**[Speculative Decoding](labs/speculative-decoding/README.md)** (`labs/speculative-decoding`) measures when a draft model makes greedy decoding faster, and when rejected draft tokens make it slower. Run Colab, local, or Modal commands from `labs/speculative-decoding`.

## Tests

From each project directory:

```sh
cd labs/kv-cache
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
```

## License

MIT. See [LICENSE](LICENSE).
