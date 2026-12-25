# Deployment: the serving image and what a host needs

The live demo is three parts (`PLAN.md` section 10.4): the storefront on a static-friendly host, a
serverless Postgres, and one small container for the API and the recommendation engine. This
document covers the container: how it is built, what it needs, and what it was measured to use.

**Status, 2026-12-26.** The image builds and runs on the development laptop, and it was measured
against a 512 MiB memory limit. It has not been deployed: creating the hosting accounts is the
owner's step (`PROGRESS.md`, "Needs the user", item 1). Nothing below was measured on a real host.

## 1. Two things, kept apart: the image and the pack

The repository holds no data and no fitted model, because the dataset states no licence. So the
image that a clone can build contains code only, and the files a host needs travel separately.

| | What is in it | Where it may go |
|---|---|---|
| **Image** (`infra/docker/api.Dockerfile`) | Python 3.12, the core dependencies from `uv.lock` (NumPy, SciPy, ONNX Runtime, FAISS, LightGBM, FastAPI), `reco/`, `apps/api/`, `configs/` | Anywhere. It holds nothing derived from the dataset. No PyTorch, no training or MLOps dependency group, no tests, no storefront |
| **Serving pack** (`reco serve pack`) | The catalog (`items.parquet`, `categories.parquet`, `manifest.json`), one directory per model the deployment profile publishes, the personas, the Lab's stored documents, and `pack.json` listing every file with its size and SHA-256 | Private storage only. It is derived from the dataset, like everything under `data/` and `artifacts/` |

The pack is exactly what an API process of that profile reads. It holds no interactions, no users,
no reviews, no training checkpoints, no logs and no key. For the `live` profile it is 48 files and
119 MB with 12 models (measured 2026-12-26).

The build context is an allow-list (`.dockerignore` ignores everything and then names what the
image needs), so data, artifacts, keys and the storefront cannot enter an image by accident,
whatever is lying in the working directory. A test keeps it that way.

```bash
reco serve pack --profile live            # -> artifacts/pack/live (gitignored)
reco serve pack --profile live --check    # verify a pack against its own manifest

docker build -f infra/docker/api.Dockerfile -t recommendstore-api .

# run it with the pack mounted
docker run --rm -p 8000:8000 --memory=512m \
    -v "$(pwd)/artifacts/pack/live:/srv" \
    -e DATABASE_URL=... -e SESSION_SECRET=... -e CORS_ORIGINS=https://your-storefront \
    -e RECO_LOAD_CATALOG=1 \
    recommendstore-api

# or bake the pack into a PRIVATE image (never push this one to a public registry)
docker build -f infra/docker/api.Dockerfile --target with-pack \
    --build-context pack=artifacts/pack/live -t recommendstore-api:private .
```

How the pack reaches a real host is an open decision of the owner, because it is a question about
the dataset's licence, not about engineering: a private image in a private registry, or a private
bucket the host pulls from at start. `PLAN.md` also names a public Hugging Face Hub repository;
that would publish files derived from the dataset and is not done.

## 2. Settings

Read from the environment. The image sets the first group; a host sets the second.

| Variable | Value in the image | Meaning |
|---|---|---|
| `RECO_PROFILE` | `live` | The deployment profile: the compact pipeline, the published model list, `Secure` cookies |
| `RECO_DATA_DIR`, `RECO_ARTIFACTS_DIR` | `/srv/data`, `/srv/artifacts` | Where the pack is mounted or baked in |
| `PORT` | `8000` | Hosts such as Cloud Run and Render set it themselves |
| `MALLOC_ARENA_MAX`, `OMP_NUM_THREADS`, `POLARS_MAX_THREADS` | `2`, `1`, `2` | Keep a small host small; see section 3 |

| Variable | Required | Meaning |
|---|---|---|
| `DATABASE_URL` | yes | `postgresql+psycopg://...` |
| `SESSION_SECRET` | yes | A long random value. The live profile refuses to start with the default |
| `CORS_ORIGINS` | yes | The storefront's origin, comma-separated if several |
| `RECO_MIGRATE` | no, default `1` | Apply database migrations before starting. Set `0` when a release job does it |
| `RECO_LOAD_CATALOG` | no, default `0` | Also load the catalog into the database. Needed once per database (48,000 items, about a minute) |
| `RECO_PRELOAD_MODELS` | no | Load every published model at start. On by default under `live` |
| `INTERNAL_TOKEN` | no | Enables the operator endpoints and the simulated-visitor label (`docs/mlops.md`). Empty: nobody can use either |
| `RATE_LIMIT_PER_MINUTE` | no, default `600` | Per client address |
| provider keys | no | The LLM layer is off without them (`docs/llm.md`) |

The storefront needs one variable at build time, `API_URL`, the address of this container
(`apps/web/next.config.ts` proxies `/api/*` to it). Because the browser only ever talks to the
storefront's own origin, the session cookie is first-party and `Secure` works behind the host's
TLS.

The entrypoint starts one worker on purpose. Canary windows, the shadow queue and the rate limiter
live in the process (`docs/mlops.md`), and a 512 MiB host has no room for a second copy of the
models.

## 3. Memory: measured against a 512 MiB limit

`PLAN.md` 10.5 sets the budget: under 450 MB resident with the default policy set loaded, so that
the image fits the 512 MB free tiers. All numbers below: 2026-12-26, the image run by Docker
Desktop on the development laptop with `--memory=512m --memory-swap=512m`, the `live` profile, the
database in another container, and two CPU-bound jobs running on the laptop at the same time.

### What happened first

The first build was killed by the kernel within seconds of the first requests (`OOMKilled=true`,
exit 137), with four concurrent visitors. It had started healthy at 247 MiB. Where the memory went,
measured step by step inside the image (resident size of one process, no HTTP):

| Step | Resident after it | Added |
|---|---|---|
| Python, NumPy, SciPy sparse, Polars | 71 MB | |
| Importing the gateway (`recoapi.main`) | 175 MB | 104 MB. The largest parts: SciPy's statistics (27 MB, pulled in by the engine through the position-bias module), the LLM layer (23 MB, loaded even when it is off), Polars, FastAPI, SQLAlchemy |
| Loading the catalog | 317 MB | 142 MB, of which about 30 MB is data that is kept. The rest is what parsing the Parquet file and tokenising 48,000 titles allocated and freed |
| Loading the 12 published models | 415 MB | 97 MB (EASE 37, ItemKNN 31, RP3beta 16, complements 10) |
| Serving every surface, 30 rounds | 417 MB | 2 MB |

The process also ran 100 threads, because OpenMP and Polars each start one per core of the machine
whatever share of it the container has.

So the steady state was already close to the limit, and three things pushed it over:

1. **Models were loaded by the first requests, and by all of them at once.** `ModelStore.get` had
   no lock: every request thread that arrived before a load had finished read the same archive
   again, so the same model existed several times at the worst moment.
2. **Freed memory was not returned.** The C allocator keeps freed pages, and with one arena per
   thread it keeps them per thread.
3. **A hundred threads.**

### What was changed

- A model is loaded once, however many requests ask for it (a lock per model in `ModelStore`).
- Under the `live` profile every published model is loaded at start, one after another
  (`RECO_PRELOAD_MODELS`), so the process has its full size before the first request, a host's
  health check sees the real size, and no request pays for a load. The first listing request used
  to take 2 s for that reason.
- After start-up loading the freed heap is handed back (`reco/serving/heap.py`: `gc.collect()` and
  glibc's `malloc_trim`).
- The image sets `MALLOC_ARENA_MAX=2`, `OMP_NUM_THREADS=1` and `POLARS_MAX_THREADS=2`.

### After

| Moment | Container memory (cgroup) | Peak so far | Process resident | Threads |
|---|---|---|---|---|
| Started, 12 models loaded | 340 MiB | 352 MiB | 420 MB (330 MB anonymous) | 24 |
| After 120 s at 10 requests a second, 4 visitors with histories | 348 MiB | 362 MiB | 430 MB | 21 |
| After the Lab pages and `/metrics`, then 60 s flat out with 8 threads | 358 MiB | 371 MiB | 440 MB | |

- The paced run: 1,199 requests, no error, p50 53 ms, p95 114 ms, p99 146 ms.
- The flat-out run: 1,448 requests, 24 a second, no error, p95 813 ms. That is one worker on a
  laptop that was busy with two other jobs; it says the container degrades by queueing, not by
  failing.
- The kernel's counters for the container after both runs: `max 0`, `oom 0`, `oom_kill 0`. The
  limit was never reached.

Read against the budget: the process's resident size, 420 to 440 MB, is under 450 MB, by little.
The number a host enforces is the container's, 371 MiB at its peak, which leaves about 140 MiB.
The two differ because the resident size counts the pages of shared libraries that are mapped
from files, and a container limit can reclaim those.

The load runner sends the session cookie back although it is marked `Secure` and the connection is
plain HTTP (`reco ops loadtest --behind-tls`), as a browser behind the host's TLS proxy would.
Without that every request would have been a new visitor with no history, and the personalised
models would have had nothing to do.

### The image as built

The table above was taken with the first image and the changed code mounted over it. The image was
then rebuilt, and that rebuild taught something of its own:

**A build on a full disk can succeed and be empty.** The rebuild of 2026-12-26, 01:42, ran while
the laptop's disk was filling. `docker build` reported no error. In the image all 263 copied
source files were 0 bytes, and so were 1,453 of the 19,345 files of the environment; the container
started, ran an empty entry script and exited with code 0 and no output. The image and its build
cache were removed. The Dockerfile now ends its runtime stage with a step that checks the entry
script is not empty and imports the gateway, LightGBM, FAISS and ONNX Runtime, so such a build
fails. After any build, the quickest check by hand is
`docker run --rm --entrypoint python recommendstore-api:local -c "import recoapi.main"`.

The image rebuilt from nothing, with that step, run as built (`--memory=512m --memory-swap=512m`,
pack mounted at `/srv`, the laptop's Postgres, an already migrated database), twice:

| | Run 1 (one CPU job on the laptop) | Run 2 (two CPU jobs) |
|---|---|---|
| `docker run` to the first 200 from `/healthz` | 16.6 s | 21.4 s |
| Container memory when healthy (peak so far) | 352 MiB (354) | 341 MiB (342) |
| First `/v1/home` | 0.20 s | 0.17 s |
| 90 s at 10 requests a second, 4 visitors | 899 requests, no error | 899 requests, no error |
| p50 / p95 / p99 | 41 / 86 / 106 ms | 52 / 111 / 172 ms |
| Container memory after the run (peak) | 349 MiB (364) | 346 MiB (361) |
| Process resident after the run | 439 MB (347 MB anonymous) | 438 MB (345 MB anonymous) |
| Kernel counters | `max 0`, `oom 0`, `oom_kill 0` | the same |

The start includes the migration check, the catalog and all 12 models. Both runs agree with the
table above: the container peaks at about 365 MiB of 512.

### What could still be taken out

Not done, because the container fits; listed so the next person knows where the memory is.

| Idea | Would save about | Cost |
|---|---|---|
| A catalog snapshot written by `reco serve pack` (arrays and the search index ready to load, no Parquet parsing or tokenising at start) | 40 to 50 MB, and start-up time | A second on-disk format of the catalog to keep in step |
| `scipy.special` in place of `scipy.stats` on the serving path | 27 MB | Rewriting six distribution calls and re-checking the experiment statistics |
| Not importing the LLM layer while its mode is `off` | 23 MB | Only until someone switches the mode in the Lab |
| Float16 scores in the item-to-item tables | 20 to 25 MB | Ties where there were none; every model's evaluation row would have to be redone |

## 4. Not measured, not done

- **Cold-start time on a real host.** On the laptop the container answers its health check 17 to
  21 s after `docker run` (section 3). A free-tier host has a fraction of a core and its own disk,
  and may add the time to pull the image; none of that is measured.
- **A real host**: CPU share (0.1 vCPU on some free tiers), its own memory accounting, its proxy.
- **Image size**: `docker image inspect` reports 346 MB and `docker images` 1.48 GB for the same
  image; what a registry stores and transfers was not looked at.
- **The pack's route to the host** (section 1) and everything that needs an account.

## 5. For the owner, when the accounts exist

1. Create the database; put its URL in `DATABASE_URL`.
2. Build the pack and choose how the host gets it (section 1).
3. Start the container once with `RECO_LOAD_CATALOG=1`, then without.
4. Build the storefront with `API_URL` set to the container's address.
5. Check `/healthz`: `profile` must be `live` and `dataset_version` the pack's.
6. Measure cold start and memory on the host and write them into section 3.

## Files

`infra/docker/api.Dockerfile`, `infra/docker/entrypoint.sh`, `.dockerignore`,
`reco/serving/pack.py`, `reco/serving/heap.py`, `reco/serving/engine.py` (`ModelStore`),
`tests/unit/test_serving_pack.py`, `tests/unit/test_serving_image.py`.
