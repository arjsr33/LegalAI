# VPS setup guide

This guide describes running the canonical API engine, MongoDB workspace store, Python evidence service, and loopback `llama.cpp` Qwen3.5-4B LoRA runtime on an Ubuntu x86_64 VPS behind Caddy HTTPS.

## 1. System dependencies

Install Node.js 22+, Python 3 `venv`, `libgomp1`, and Poppler (`poppler-utils`):

```bash
sudo bash deploy/vps/admin-dependencies.sh
```

To install Caddy alongside system dependencies, pass `--with-caddy` (or use `deploy/vps/admin-https-dependencies.sh`).

## 2. Application dependencies, MongoDB, and corpus

From the repository checkout (e.g., `~/bharat-legal-ai`):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-semantic.txt
npm ci
python3 deploy/vps/install_mongodb.py
.venv/bin/python scripts/restore_reference_corpus.py --download
.venv/bin/python scripts/build_corpus.py
.venv/bin/python scripts/build_index.py
.venv/bin/python scripts/prepare_semantic.py --skip-download
```

`deploy/vps/install_mongodb.py` downloads and verifies the pinned MongoDB archive recorded in `deploy/vps/mongodb_source.json` into `~/.local/opt/bharat-legal-ai/`.

## 3. Private server configuration

Generate a mode-`0600` private environment file (never commit real secrets to Git):

```bash
install -d -m 0700 "$HOME/.config/bharat-legal-ai"
node scripts/create_demo_access.mjs \
  --output "$HOME/.config/bharat-legal-ai/server.env" \
  --origin 'https://FRONTEND_ORIGIN' \
  --vercel-proxy
```

Copy the generated `BLA_PROXY_SECRET` value into the Vercel backend's `VPS_PROXY_SECRET` environment variable, and append non-secret runtime paths matching `deploy/vps/server.env.example`.

## 4. Systemd user services

Install and start the loopback services:

```bash
bash deploy/vps/install-user-services.sh
systemctl --user start bharat-legal.target
systemctl --user status 'bharat-legal-*.service' --no-pager
```

| Unit | Listener | Role |
| --- | --- | --- |
| `bharat-legal-mongo.service` | `127.0.0.1:27018` | Local MongoDB workspace store (0.25 GiB WiredTiger cache) |
| `bharat-legal-python.service` | `127.0.0.1:8000` | FastAPI evidence, role classifier, MiniLM retrieval, and LLM client |
| `bharat-legal-express.service` | `127.0.0.1:3000` | Express API & workspace layer behind `X-Bla-Proxy-Key` |
| `bharat-legal-qwen.service` | `127.0.0.1:8081` | Optional loopback `llama-server` Qwen3.5-4B (+ `v3` LoRA via drop-in) |

To keep services running across reboots:

```bash
sudo loginctl enable-linger "$USER"
systemctl --user enable bharat-legal.target
```

### Enabling the `v3` LoRA drop-in

1. Install the base Qwen3.5-4B Q4_K_M GGUF and `llama.cpp b12810` runtime:
   ```bash
   .venv/bin/python scripts/setup_llm.py --model 4b
   ```
2. Place the SHA-256-verified `bharat_legal_v3_lora_f16.gguf` adapter at `models/generative/adapters/bharat_legal_v3_lora_f16.gguf`.
3. Install a systemd drop-in modeled on `deploy/vps/systemd/bharat-legal-qwen-v3-lora.conf.example` on `bharat-legal-qwen.service`, and set on `bharat-legal-python.service`:
   - `LOCAL_LLM_URL=http://127.0.0.1:8081`
   - `LOCAL_LLM_PROTOCOL=consumer_evidence_selection_v3`
   - `LOCAL_LLM_MANIFEST=models/generative/v3_lora_manifest.json`
4. Enable `BLA_ANSWER_PREVIEW=1` in the private `server.env` for authenticated JWT / preview sessions.

## 5. Reverse proxy (Caddy)

Merge `deploy/vps/Caddyfile.template` into your server's Caddy configuration (setting `flush_interval -1` for NDJSON streaming and `Cache-Control: no-store, no-transform` for `/api/*`), validate with `caddy validate`, and reload Caddy. Keep ports `3000`, `8000`, `8081`, and `27018` bound strictly to `127.0.0.1`.
