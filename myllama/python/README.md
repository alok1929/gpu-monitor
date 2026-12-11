# myllama_server

OpenAI-compatible FastAPI front-end for the myllama C++ engine.

See the main [myllama README](../README.md#running-myllama-as-an-api-server) for setup,
startup, DHARA env vars, and API examples.

```bash
cd myllama
pip install -r python/requirements.txt
cmake -S . -B build -DMYLLAMA_BUILD_PYTHON=ON && cmake --build build -j --target myllama_engine
PYTHONPATH=python python -m myllama_server --model ./models/gemma-3-1b-it-Q4_K_M.gguf --prefix-cache
```
