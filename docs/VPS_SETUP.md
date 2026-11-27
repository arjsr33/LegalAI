# Prepared VPS deployment

Prepared 27 November 2026 for the existing Hostinger Ubuntu 26.04 LTS x86_64
server. These files describe an installation that can be reviewed before it is
run. Preparing them did not install system packages, start persistent application
services, publish a website, change DNS, change SSH or replace a proxy configuration.
The separate private Qwen benchmark is recorded in
[VPS_QWEN_BENCHMARK.md](VPS_QWEN_BENCHMARK.md).

The inspected VM has two exposed AMD EPYC 9355P CPU cores, about 7.7 GiB RAM and
about 94 GB free disk. Four billion parameter Qwen CPU inference has run there;
the full website, database, source index and model still need an integrated
resource and workflow check. No GPU or paid model API is required for this path.
The benchmark does not establish that its generated legal comparisons are correct.

## Intended layout

```text
React/Tailwind frontend on Vercel, with its own HTTPS frontend hostname
              |
              | authenticated HTTPS requests, credentials included
              v
Cloudflare DNS/proxy for the selected API hostname
              |
              v
HTTPS reverse proxy on the VPS (Caddy example supplied)
              |
              v
Express/Helmet, 127.0.0.1:3000, public access mode, API only
         |                         |
         v                         v
Python, 127.0.0.1:8000        MongoDB, 127.0.0.1:27018
         |
         v
Qwen 4B, 127.0.0.1:8081, one request at a time
```

Vercel serves the browser application; it does not execute this Qwen process.
Python and the model remain on the same VPS and communicate over loopback.
The public gateway requires the private demonstration password and an allowed
frontend origin. This is a single shared demonstration workspace, not isolated
accounts for different clients. Do not enter confidential client material into
the shared demonstration.

Use sibling subdomains of a domain you own for the frontend and API when
possible. For example, `legal.example.com` and `api.legal.example.com` are
placeholders, not selected project domains. A default `vercel.app` address and an
unrelated API domain are cross-site; browser restrictions on third-party cookies
can prevent the login session from working even when CORS is correct. Test the
actual browser and hostnames. CORS allows only exact configured HTTPS origins;
do not add wildcard Vercel preview domains.

## 1. Install the administrator dependencies

The SSH account currently cannot use passwordless sudo. Run this yourself inside
the VPS terminal, after the reviewed repository is at `~/bharat-legal-ai`:

```bash
cd "$HOME/bharat-legal-ai"
sudo bash deploy/vps/admin-dependencies.sh
```

Enter a sudo password only in the terminal when prompted. The script runs
`apt-get update` and installs Ubuntu's `nodejs`, `npm`, `python3-venv`, `libgomp1`
and `poppler-utils`. It checks that Node is at least version 22. It does not run a
distribution upgrade or install a GPU framework, Docker, MongoDB system service
or third-party package repository. It does not start the application. The
prepared Ubuntu package metadata offered Node 22.22.1; the script checks the
actual installed version rather than assuming that observation is permanent.

Do not add `--with-caddy` until an HTTPS proxy is selected and the existing
server configuration has been inspected. That explicit flag additionally
installs Ubuntu's Caddy package; its package scripts may start a default Caddy
service. It still does not install this project's proxy configuration.

## 2. Prepare application files without administrator access

Use `~/bharat-legal-ai` as the dedicated repository directory; the supplied user
units deliberately refer to that path. Do not reuse the benchmark directory as
the application root. Preserve any existing MongoDB workspace separately before
moving data or changing an application revision.

For a fresh checkout, install the project dependencies:

```bash
cd "$HOME/bharat-legal-ai"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-semantic.txt
npm ci
python3 deploy/vps/install_mongodb.py
```

The Mongo helper downloads the official **Ubuntu 26.04 x86_64 MongoDB 9.0.4**
archive, checks its SHA-256 against the official pinned checksum, extracts it
under `~/.local/opt/bharat-legal-ai/mongodb-9.0.4` and runs `mongod --version`.
It does not start a database or install system packages. An existing mismatched
installation or a checksum mismatch stops preparation. Source URLs and the
checksum are in [mongodb_source.json](../deploy/vps/mongodb_source.json).
The binary archive was not downloaded as part of writing these deployment files.
Any missing shared-library error must be resolved against the official supported
package requirements before starting it.

MongoDB's official platform matrix requires **9.0.4 or later on Ubuntu 26.04**;
do not substitute an older 8.x/9.0.0–9.0.3 binary or assume an older Ubuntu
archive is supported. This pin is for reproducibility, not a claim that 9.0.4
is the newest security release. Review official supported updates before an
ongoing public deployment.
[MongoDB platform support](https://www.mongodb.com/docs/community-platform-support/),
[official downloads](https://www.mongodb.com/try/download/community),
[pinned publisher checksum](https://fastdl.mongodb.org/linux/mongodb-linux-x86_64-ubuntu2604-9.0.4.tgz.sha256).

Restore the manifest-checked source corpus and model artifacts using
[REPOSITORY_DATA.md](REPOSITORY_DATA.md). On a fresh repository without a prepared
index, the relevant existing commands are:

```bash
.venv/bin/python scripts/restore_reference_corpus.py --download
.venv/bin/python scripts/build_corpus.py
.venv/bin/python scripts/build_index.py
.venv/bin/python scripts/prepare_semantic.py --skip-download
python3 scripts/setup_llm.py --model 4b
```

Check the scripts' `--help` and current handoff before running restore/build
commands against already prepared data. A verified asset transfer may already
supply these outputs. The separate 4B setup preserves the 2B installation; it
does not retrain or replace the frozen rhetorical-role classifier. The existing
4B benchmark weights may be reused only after their hash and runtime provenance
are checked. Do not download a second unneeded copy simply to change paths.

The expected prepared files include `data/app/research.db`,
`data/processed/semantic/index_manifest.json`, the corpus JSONL and original PDFs,
the registered classifier, MiniLM artifacts, Qwen 4B weights/runtime and the
4B source manifest at
`models/generative/candidates/qwen3.5-4b/source_manifest.json`.

## 3. Create private server access settings

Choose the final frontend origin first. This example must be edited to the
actual HTTPS frontend hostname; it has no trailing slash or path:

```bash
install -d -m 0700 "$HOME/.config/bharat-legal-ai"
node scripts/create_demo_access.mjs \
  --output "$HOME/.config/bharat-legal-ai/server.env" \
  --origin 'https://FRONTEND_ORIGIN'
```

The helper asks for the demonstration password with terminal input hidden. It
writes a password hash and a random session secret to a new **mode-0600** file;
it refuses to overwrite an existing file. Never paste a password or private key
into chat, a shell command argument, a public Git file or a `VITE_*` variable.
Append these nonsecret runtime settings to that newly created private file:

```bash
cat >> "$HOME/.config/bharat-legal-ai/server.env" <<'RUNTIME_SETTINGS'
PORT=3000
MONGO_URI=mongodb://127.0.0.1:27018
MONGO_DB=bharat_legal_ai
PYTHON_API_URL=http://127.0.0.1:8000
LOCAL_LLM_URL=http://127.0.0.1:8081
LOCAL_LLM_MANIFEST=models/generative/candidates/qwen3.5-4b/source_manifest.json
BHARAT_ML_THREADS=2
OMP_NUM_THREADS=2
OPENBLAS_NUM_THREADS=2
MKL_NUM_THREADS=2
TOKENIZERS_PARALLELISM=false
RUNTIME_SETTINGS
```

`LOCAL_LLM_URL` deliberately has **no `/v1` suffix**; Python appends the API
paths. `LOCAL_LLM_MANIFEST` identifies the actual 4B candidate for answer/cache
provenance. The complete shape, with deliberately invalid secret placeholders,
is in [server.env.example](../deploy/vps/server.env.example). Treat that file
as a reference, not as usable access credentials. Do not print the real file in
logs or copy it into the repository. All four services run under the same SSH
account; environment-file permissions do not isolate secrets from that account.

## 4. Install and start independent user services

Once preparation and access configuration have passed:

```bash
bash deploy/vps/install-user-services.sh
systemctl --user start bharat-legal.target
systemctl --user status 'bharat-legal-*.service' --no-pager
```

The installer copies only this application's user units and reloads the user
manager. It does not start or enable them. It requires the private environment
file to be owned by the current user with mode 0600, validates public access
settings and refuses to overwrite a different existing unit. The explicit
`start` command is separate and starts these components:

| Unit | Listener | Settings |
| --- | --- | --- |
| `bharat-legal-mongo.service` | `127.0.0.1:27018` | 0.25 GiB WiredTiger cache; persistent data under `~/.local/share/bharat-legal-ai/mongodb` |
| `bharat-legal-qwen.service` | `127.0.0.1:8081` | 4B candidate; context 4096; two threads; microbatch 64; one slot; CPU only |
| `bharat-legal-python.service` | `127.0.0.1:8000` | Project `.venv`; prepared evidence/semantic indices; waits for Qwen health |
| `bharat-legal-express.service` | `127.0.0.1:3000` | Public authenticated API mode; waits for MongoDB port and Python health |

Unit files are installed with mode 0644 on the VPS Linux filesystem. The laptop's
NTFS checkout reports broad executable/write bits for repository files, so
validate the installed copies on Linux rather than copying those mount modes.

The model's alias is `qwen3.5-4b-candidate`; this describes the installed
candidate, not a claim that its answers have passed legal review. The proxy is
the only intended internet-facing component. Do not run `npm start` alongside
these units: the local launcher manages its own children and is a different
startup path. Health checks in the user units deliberately use the private
Python/Qwen endpoints because public Express health may require authentication.

Inspect individual failures without exposing the private environment file:

```bash
journalctl --user -u bharat-legal-qwen.service -n 80 --no-pager
journalctl --user -u bharat-legal-python.service -n 80 --no-pager
journalctl --user -u bharat-legal-express.service -n 80 --no-pager
```

User services are normally tied to the user's systemd manager. To run after
logout and after reboot, a later administrator step is needed:

```bash
sudo loginctl enable-linger "$USER"
systemctl --user enable bharat-legal.target
```

These commands are **not executed by either preparation script**. Check
`loginctl show-user "$USER" -p Linger` and verify the service state after a fresh
login/reboot rather than assuming persistence. No SSH daemon changes or blanket
home-directory permission changes are required.

## 5. Configure the chosen HTTPS host and Vercel frontend

Hostname choices are still placeholders in this preparation. Once selected:

1. Configure the API DNS record and a valid origin HTTPS certificate.
2. Merge the reviewed [Caddy site fragment](../deploy/vps/Caddyfile.template)
   into the server's actual configuration, replacing `API_HOST`. Preserve
   existing sites. Validate the full resulting configuration with `caddy validate`
   before a separately authorized reload. The fragment disables response
   buffering through `flush_interval -1`, permits long upstream reads and sends
   `no-store, no-transform` for API responses.
3. Use Cloudflare **Full (strict)** when proxying an origin with a valid
   certificate. Bypass caching for this API hostname or `/api/*`; never apply
   a cache-everything rule to authenticated research/session responses.
4. In Vercel, set the React project root to `Website/frontend`, use the checked-in
   Vite configuration and set the public build variable
   `VITE_API_BASE_URL=https://API_HOST`. The browser calls the VPS API directly;
   do not route model generation through a normal Vercel function.
5. Keep the exact deployed frontend origin in `ALLOWED_FRONTEND_ORIGINS`, then
   restart only the Express unit if that setting changes. A changed frontend
   API URL requires a new frontend build.

The application sends NDJSON heartbeat lines during long model preparation;
the proxy must forward those lines promptly. Cloudflare currently documents a
125-second proxy read timeout for the ordinary proxy path, configurable for
Enterprise zones. Setting Caddy's timeout to 12 minutes does not change a
Cloudflare limit. Verify the actual streamed response through the selected
domain; if it still fails, investigate buffering and timeout behavior rather
than assuming the private benchmark proves public streaming.
[Cloudflare connection limits](https://developers.cloudflare.com/fundamentals/reference/connection-limits/),
[Caddy streaming and transport options](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy).

This plan does not alter the server firewall or expose ports 3000, 8000, 8081 or
27018. Inspect the existing firewall/provider rules when configuring HTTPS; keep
the internal listeners on loopback. A Cloudflare proxied DNS entry is not a
replacement for application authentication or an origin access policy.

## Acceptance and rollback

Before calling this deployed, verify all four actual service states, the HTTPS
login/logout flow, allowed and rejected CORS origins, original PDF access,
scenario search, a full streamed model request, citations/quotations, saved notes
and persistence after service restart. Test desktop and mobile. Record measured
peak memory and latency with the complete stack running. One model generation
at a time is the initial capacity limit; multiple active requests are rejected
with an explicit busy response rather than promised concurrent inference.

A generated explanation that has valid citations can still misinterpret its
sources. Preserve the failed 2B and 4B development receipts and distinguish runtime
readiness from legal-answer quality; see [GROUNDED_LLM.md](GROUNDED_LLM.md).

Preparation checks passed Bash syntax, Python syntax and unit-section parsing.
The local `systemd-analyze --user verify` also parsed the units, but exited
unsuccessfully because the VPS-specific Node, MongoDB and virtual-environment
paths are absent on the laptop; it reported the NTFS file-mode warnings described
above and an unrelated system `spice-vdagent` unit warning. This is not a passed
service-runtime check. Run the following against the installed VPS copies before
starting them, and resolve any reported failure:

```bash
systemd-analyze --user verify --man=no \
  "$HOME/.config/systemd/user/bharat-legal-express.service" \
  "$HOME/.config/systemd/user/bharat-legal-mongo.service" \
  "$HOME/.config/systemd/user/bharat-legal-python.service" \
  "$HOME/.config/systemd/user/bharat-legal-qwen.service" \
  "$HOME/.config/systemd/user/bharat-legal.target"
```

The Caddy fragment has been checked against the linked directive documentation;
the full server configuration still needs native `caddy validate` on the VPS.

To stop only this application's services:

```bash
systemctl --user stop bharat-legal.target
```

To remove boot activation, separately run `systemctl --user disable
bharat-legal.target`. These commands preserve models, sources, private access
settings and MongoDB data. Restore a previous application checkout/proxy fragment
only after recording what changed; never delete the MongoDB directory as a
rollback shortcut. Back up that database through an appropriate consistent
MongoDB backup procedure, in addition to source/model manifests and the protected
server configuration. No deployment command here changes another application's
service or Docker configuration.
