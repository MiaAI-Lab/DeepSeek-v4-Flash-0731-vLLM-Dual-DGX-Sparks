# DeepSeek-V4-Flash-0731 · DSpark · 2x DGX Spark

Run DeepSeek-V4-Flash-0731 with tensor parallelism across 2 DGX Sparks using vLLM 0.26 and NVFP4 quantization.

## Quick Start

```bash
./start.sh
```

This will:
1. Clone the recipe repo
2. Build the runtime image on both nodes
3. Download model weights from HuggingFace
4. Start vLLM with TP=2 across both nodes
5. Run a smoke test

## Docker Image

Pre-built image available on GitHub Container Registry:

```
ghcr.io/miaai-lab/deepseek-v4-flash-0731-dspark:latest
```

Pull manually:
```bash
docker pull ghcr.io/miaai-lab/deepseek-v4-flash-0731-dspark:latest
```

## Usage

```bash
./start.sh              # Full bring-up
./start.sh --quick      # Skip build + download, just start
./start.sh --rebuild    # Force image rebuild
./start.sh stop         # Stop both nodes
./start.sh status       # Check status
./start.sh logs         # Tail logs
./start.sh smoke        # Run smoke test
./start.sh update       # Pull latest recipe, then start
```

## API Endpoint

Once running, the OpenAI-compatible API is available at:

```
http://10.0.0.1:8888/v1
```

Example:
```bash
curl http://10.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4-flash-dspark","messages":[{"role":"user","content":"hi"}],"max_tokens":32}'
```

## Configuration

Edit the CONFIG block in `start.sh` for your cluster:

- `HEAD_IP` - Head node IP (default: 10.0.0.1)
- `WORKER_SSH` - Worker SSH (default: zurih@10.0.0.2)
- `VLLM_PORT` - API port (default: 8888)
- `MAX_MODEL_LEN` - Max context length (default: 327680)
- `MAX_NUM_SEQS` - Max concurrent sequences (default: 16)

## Requirements

- 2x DGX Spark nodes with InfiniBand/RoCE
- Docker with compose plugin
- SSH key access to worker node
- HuggingFace account (for model download)

## License

See [LICENSE.md](LICENSE.md)
