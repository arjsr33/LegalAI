# Deployment choices

Verified against the linked official documentation on 26 November 2026. This is
deployment guidance, not a record of a published site. No cloud account, database,
custom domain or deployment was created by writing this document.

The selected application stack is React with Tailwind CSS, an Express gateway
using Helmet, MongoDB for application persistence, and the existing local Python
document/search/ML service. The local stack now starts on port 3000 with a verified
real MongoDB connection and persistence checks. The Python service and its
source-linked SQLite/FTS5 index remain internal components. A new frontend stack
does not require retraining the saved classifier. Public deployment has not run.

## A custom domain is optional

**PostgreSQL does not require buying a domain.** A local database can use
`localhost`, an IP address or a Unix socket. A hosted database supplies its own
connection endpoint. PostgreSQL's official connection-string documentation
explicitly supports local hosts, IP addresses and sockets. A website's custom
domain and a database server's connection address serve different purposes.
[PostgreSQL connection documentation](https://www.postgresql.org/docs/current/libpq-connect.html#LIBPQ-CONNSTRING)

MongoDB likewise supports local host/port connections and Atlas connection
strings. The application needs access to a database deployment and appropriate
credentials, rather than ownership of a website domain.
[MongoDB Node driver connection targets](https://www.mongodb.com/docs/drivers/node/current/connect/connection-targets/)

Vercel supplies a `.vercel.app` deployment address. A purchased custom domain is
an optional naming choice.
[Vercel domains](https://vercel.com/docs/domains/working-with-domains)

The decision to use MongoDB should therefore follow the desired JavaScript stack
and data model. The domain requirement is not a reason to reject PostgreSQL.

## Verified college rehearsal: local execution

Keep the complete demonstration on the existing laptop. The intended request
path is:

```text
Browser with React/Tailwind
        |
        v
Local Express gateway with Helmet
        |                         |
        v                         v
Local Python research service   MongoDB workspace persistence
        |
        v
Saved corpus, SQLite/FTS5 index and trained CPU classifier
```

The Python process retains the verified model and legal-source pipeline.
Express coordinates browser requests and the application persistence layer.
MongoDB can store research notes, saved selections and review records without
turning model predictions into independently verified legal labels. Verify the
final implemented storage ownership before presenting the architecture.

For an offline demonstration, MongoDB must also run locally. Atlas requires
network access, so an Atlas-backed workspace must not be described as fully
offline. A browser that displays local pages alone does not prove the database
path works without the internet.

The implemented launcher uses `npm run build` followed by `npm start`. It prints
the local website URL `http://127.0.0.1:3000`, uses Python on port 8000 and local
MongoDB on port 27018, and starts/reuses healthy services. The Python evidence
index remains `data/app/research.db`. The optional development command is
`npm run dev`, with Vite on port 5173. These commands come from
`Website/backend/src/launch.mjs`. Startup and real MongoDB persistence have been verified;
the final application reports retain the scope of the broader checks.
Do not launch a second conflicting service on the same port.

The initial MongoDB directory on this project's NTFS volume failed WiredTiger
initialization during this run. The revised launcher stores MongoDB state in
`~/.local/share/bharat-legal-ai/mongodb` by default and accepts an explicit
`MONGO_DB_PATH` on a suitable Linux filesystem. It records the selected absolute
path in `.cache/service-logs/service-paths.json` and checks for at least 1 GiB of
free space before starting a new database process. That is an application startup
guard, not a guarantee about future disk use. Corpus, models and evaluation
artifacts remain on the project drive. MongoDB's official Linux guidance
recommends XFS or EXT4 and prefers XFS for WiredTiger. This recommendation is
separate from the particular initialization failure observed here.
[MongoDB filesystem guidance](https://www.mongodb.com/docs/manual/administration/production-notes/)

## Public website options

| Option | What it provides | Work still required |
| --- | --- | --- |
| Local full stack | Presentation on the laptop with the real saved model and corpus | Verify Express/Python/MongoDB integration, persistence and clean startup. |
| Vercel React frontend only | A public web interface | Supply a reachable backend. A local-only Python URL cannot serve remote visitors. |
| Vercel React and Express, hosted MongoDB, separate Python host | A possible public web tier and persistent workspace database | Host the corpus/ML service separately, configure secure service connectivity, source-file storage and actual end-to-end checks. |
| Existing Hostinger KVM 2 VPS | A proposed home for Express, Python, MongoDB and CPU Qwen inference | The user already has Ubuntu 26.04 LTS and 100 GB storage. Actual free RAM, CPU capabilities, existing applications and performance have not been inspected. SSH/server work is deferred at the user's request. |

These are architecture options, not measured deployment guarantees or pricing
quotes. The presentation deadline favours the working local stack first.

## What Vercel does and does not establish

Vercel supports Express. Its current Express integration packages the application
as a single Vercel Function. Static frontend assets need the platform's static
asset pipeline: the official Express guide states that `express.static()` is
ignored on Vercel and points to `public/**` for static files. Review the React
build/output settings when producing a deployment configuration.
[Express on Vercel](https://vercel.com/docs/frameworks/backend/express)

Vercel also supports Python Functions. This does not automatically move the
running local Python service, trained artifact, SQLite index, original PDFs or
Poppler binary into a deployment. Packaging Python inference as a Function would
be a separate engineering task with dependency, executable, filesystem, cold-start
and resource checks. This project has not demonstrated that deployment path.
[Vercel Python runtime](https://vercel.com/docs/functions/runtimes/python)

Functions have execution, memory and bundle limits that vary by runtime, plan and
feature availability. Check the current documented limits before selecting a
deployment layout. The local laptop's model timings do not predict serverless
latency or cost.
[Vercel Function limits](https://vercel.com/docs/functions/limitations)

Vercel's documented Function filesystem provides read-only application files and
temporary scratch storage. Treat a writable local SQLite database, JSON file or
export directory as unsuitable durable state for that deployment. Use persistent
storage for workspace edits and source files. A packaged read-only search index
is a different design from a mutable shared database.
[Vercel runtime filesystem](https://vercel.com/docs/functions/runtimes#file-system-support)

In particular, a cloud Express process calling `http://127.0.0.1:8000` addresses
its own execution environment. It does not reach the student's laptop. A public
deployment needs a reachable research-service endpoint or an explicitly designed
deployment containing that service. Keeping Python private/local means keeping
the complete working demonstration local.

The current `Website/backend/src/app.mjs` enforces a loopback Python-service address and
accepts browser write origins only from loopback hosts. Consequently, changing
only a hosting environment variable does not make this gateway public-ready.
A public web tier would need an intentional service-address/origin configuration
and an appropriate access model, followed by separate deployment checks. The
current launcher also manages local child processes, rather than supplying a
Vercel Function entry point.

## MongoDB and gateway configuration

For Atlas, use a database user's connection string and allow the application
server's outbound network addresses through the project's IP access list. An
Atlas account login alone is not the application's database credential. Keep
the connection string on the server rather than embedding it in the React build.
[MongoDB driver connections](https://www.mongodb.com/docs/drivers/node/current/connect/connection-targets/),
[Atlas IP access list](https://www.mongodb.com/docs/atlas/security/ip-access-list/)

The implemented server keeps its MongoDB client at service scope and its health
route checks both MongoDB and the Python service. It uses MongoDB as the
authoritative mutable store and does not silently fall back to a JSON file or
memory. A running health check and restart/persistence test remain necessary
evidence of a successful configuration.

Helmet configures security-related HTTP headers. It does not replace
authentication, authorization, input validation or database access controls.
Check the content-security policy against the actual frontend and local PDF
viewer so that required scripts and source frames work without disabling the
policy wholesale.
[Express production security guidance](https://expressjs.com/advanced/best-practice-security/)

## Evidence required before calling a deployment complete

- The React build opens through the intended gateway or hosting route.
- Express reaches the correct Python service and MongoDB deployment.
- Search and original PDF/page access work for a visitor in the target setup.
- A saved passage, note and correction persist across application restarts.
- Packet export preserves original quotations and source citations.
- The visible storage/health status identifies the actual persistence mode.
- Runtime secrets stay out of frontend assets and versioned examples.
- The recorded deployment URL, tested commit/configuration and limitations match
  the report and presentation.

No authentication, account provisioning or public deployment action is part of
this documentation audit. The local application can be completed and evaluated
without purchasing a domain.

## Local interface verification

Browser capture recovered on 27 November 2026. The React search, original-page
reader, case comparison and research packet were exercised through the real
interface, and five authentic screenshots were saved under `output/screenshots/`.
The v2 presentation uses these images. Mobile library and packet layouts were
also inspected at a 390-pixel viewport without horizontal overflow.

The earlier screenshot-service failure is historical; no earlier prototype image
is represented as the current React UI. The local website remains distinct from
public deployment. See `reports/application/browser_qa.json` and the phase log for
recorded workflow and restart evidence.

## Qwen and a Vercel web tier (27 November revision)

The current Qwen model is a persistent local llama.cpp process on port 8081.
Deploying the React/Express website does not move that process to Vercel. A
`127.0.0.1` URL in deployed server code points at the cloud instance, not at the
student's laptop; the current localhost-only service guards are intentional and
must be adapted through an authenticated deployment configuration before hosting.

For the free Hobby setup, run generation separately. Current ordinary Vercel
function documentation lists Hobby memory of 2 GB and maximum duration of 300
seconds, with ordinary uncompressed bundles of 250 MB (500 MB for Python).
Larger-function beta options exist, so this is a recommendation for this project,
not a claim that all Vercel products can never execute any model. Our Qwen file
alone is about 1.27 GB, loaded runtime RSS was about 1.9 GiB, and the first full
CPU draft took 264.25 seconds before any cloud cold-start overhead. Packaging a
persistent llama.cpp server into the free web function is not the chosen design.
[Vercel function limits](https://vercel.com/docs/functions/limitations)

Practical deployment choices:

| Choice | Request path | Operational consequence |
| --- | --- | --- |
| Hosted LLM API for the public version | Vercel UI/API → hosted research service → selected LLM provider | No laptop uptime dependency; provider/model/terms, spending cap, credentials and actual response quality must be selected and checked. Local Qwen remains available for offline work. |
| Self-hosted Qwen | Vercel web tier → authenticated persistent Python/Qwen host | Needs an always-on machine with suitable RAM/CPU or GPU and persistent corpus storage; costs and performance are not yet measured. |
| Temporary laptop demonstration | Vercel web tier → secured reachable laptop gateway → local services | Laptop, model, internet and tunnel must remain running. This is not independent 24/7 cloud hosting. Expose an authenticated gateway, not MongoDB or an unrestricted model port. |

A Cloudflare Quick Tunnel supplies a temporary development URL, has no uptime
promise and does not support SSE. The current application streams NDJSON rather
than EventSource, but its buffering/streaming and authentication still need actual
end-to-end testing; a Quick Tunnel is not asserted to be a drop-in production
solution. A named production tunnel has different setup requirements.
[Cloudflare tunnel guidance](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

The user has identified an existing Hostinger KVM 2 VPS; the proposed deployment
is described below. No new paid hosting, tunnel or external LLM connection has
been created. The current single local workspace also
requires authentication and user-data isolation before use by multiple public
visitors. Keep provider keys on the backend; legal scenarios must not be sent to
an unselected external inference provider by default.

## Existing Hostinger VPS decision (27 November 2026)

The user has Ubuntu 26.04 LTS on Hostinger KVM 2, with 100 GB storage. They first
deferred access and later supplied working SSH access and selected Vercel for the
frontend. Do not treat feasibility or a private benchmark as a completed public
deployment. Hostinger's
current KVM 2 specification is two vCPU cores, 8 GB RAM and 100 GB NVMe storage.
The instance was subsequently inspected: two exposed EPYC cores, about 7.7 GiB
RAM and 94 GB free disk. [Hostinger plan specifications](https://www.hostinger.com/in/vps-hosting)

Self-hosted Qwen inference with the downloaded Apache-2.0 weights and CPU
llama.cpp does not require LLM API credits or GPU credits. The existing VPS
subscription still applies. Paid GPU hosting or a metered inference provider
would be separate optional choices, not prerequisites for this design.
[Qwen model licence](https://huggingface.co/Qwen/Qwen3.5-2B),
[llama.cpp](https://github.com/ggml-org/llama.cpp)

The pinned 2B Q4_K_M weights are 1.27 GB and the local loaded process was about
1.9 GiB RSS. Two full local development answers took 219.50 and 264.25 seconds;
both failed answer-quality review. These are laptop observations, not VPS speed
or correctness guarantees. The 4B Q4_K_M candidate is a 2.71 GB file; its total
RAM use with context and the application must be measured before selection.
File size alone does not establish runtime memory requirements.

Use the existing plan first, test one active generation with a queue, and retain
memory for Ubuntu, the website, retrieval and MongoDB. A small-model deployment
has ample disk capacity within 100 GB if sufficient space is free; CPU, RAM and
source-grounded answer quality are the deciding constraints. Do not purchase GPU
or API credits before those checks. This VPS is proposed for inference, not
full language-model training.

The user's selected layout serves React from Vercel and calls the authenticated
HTTPS gateway on the VPS directly. Python, Qwen and MongoDB remain on loopback.
Cloudflare can proxy both public hostnames, with coordinated certificate and
cache configuration. Putting a proxy before Vercel requires preserving its
certificate-validation paths and checking the resulting deployment, rather than
assuming a second proxy is transparent.
[Vercel reverse-proxy guidance](https://vercel.com/kb/guide/can-i-use-a-proxy-on-top-of-my-vercel-deployment).

Separate-origin API/PDF/export URLs, exact credentialed CORS and an authenticated
single demonstration workspace are now implemented. The cookie uses Secure,
HttpOnly and SameSite=Lax, so deploy frontend/API under the same registrable
domain; do not assume the default `vercel.app` hostname will authenticate to an
unrelated API domain. No real multiuser isolation has been added.

Qwen 4B has run privately on the VPS, but useful case-comparison quality is still
unresolved. Its full-context timings and failures are recorded separately from
the small startup probe. Full public HTTPS/auth/streaming and integrated resource
checks remain pending. Follow [VPS_SETUP.md](VPS_SETUP.md),
[VPS_QWEN_BENCHMARK.md](VPS_QWEN_BENCHMARK.md) and the latest work log.
