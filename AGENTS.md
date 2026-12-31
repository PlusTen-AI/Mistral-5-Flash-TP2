# AGENTS.md — for an AI agent installing or running this server

You are setting up Mistral's Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, served from Mia-AiLab's FITQ2
3.5bpw pack) on two GB10 machines (DGX Spark) for a person. This page is the whole procedure: each step, the command, what a good result looks like, and when
to stop and ask. The README has the background.

**Done means:** `./start.sh` ends with `[start] ready · … · http://<head>:8888/v1`, and a chat request to that URL
returns text. Then tell the person the URL, the model name (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) and the API
key if one was set.

## Rules

- **Install nothing on the hosts.** No `sudo`, `apt`, `pip`, driver, network or system changes. Everything runs in the
  project's Docker image. If a prerequisite is missing, stop and tell the person what is missing and what to run.
- **Ask before you touch anything that is not this repo.** Other containers, GPU processes, ports, files outside the
  repo folder and the weights folder: report them and let the person decide. Never stop another workload to make room
  on your own. Never delete a weights folder.
- **Settings go in `serve.local.toml`** (git ignores it). Do not edit `serve.toml` or `serve.model.toml`. Do not put an
  API key on a command line; it goes in `serve.local.toml` or `M5F_SERVER_API_KEY`.
- **Long steps are normal.** The first image build takes 10–30 min, the pack download 182.5 GB. Run them in the
  background and follow the output; do not cancel them for being slow.
- **Say what you measured and what you assumed.** Do not report success before the checks below pass.

## Ask the person first

1. Which machine is the head (serves the API) and how it reaches the other one by ssh (`user@host` or a
   `~/.ssh/config` name).
2. Whether the pack `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw` (182.5 GB: `config.json`,
   `fitq_manifest.json`, `tekken.json`, `model.safetensors.index.json` and 36 `model-*.safetensors`) is already there,
   and at which path:
   - on both machines, at the same path (the usual way: `cluster.weights_on = "both"`, the default), or
   - on the head only (`weights_on = "head"`: the worker reads its half over the cable while loading and keeps only
     the small files at the same path).
   If not: a folder with ~185 GB free at the same path on both machines (on the head only with `weights_on = "head"`;
   the same path must be creatable on the worker), and whether to download now.
3. Optional: a port other than 8888, an API key, fewer than 16 requests at once or a smaller KV pool. The prefix cache
   is on: idle conversations' KV is saved on each machine's disk (up to 64 GiB a machine, in `<paths.work>/prefix`;
   `prefix.disk_gib`, `prefix.dir`) and stays across restarts. Say so, and set `prefix.enabled = false` if the person
   does not want conversations kept on disk. 4. Nothing to ask for the drafter sidecar (README, Weights:
   `model-drafter-nvfp4.safetensors` and `drafter.json`, 0.98 GB): `./start.sh download` puts it beside the pack, also
   into a folder that already holds the pack. Without it the server still drafts (the pack's own MTP layer), slower.
   5. Optional: the ablit variant (README, Weights) — only if the user asks for it. After the pack is in place,
   `./start.sh download --ablit` makes `<paths.weights>-ablit` on both machines (the serving folder's files
   hard-linked + `model-ablit-r1.safetensors` and `ablit.json` from
   `Plus-Ten/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw-ablit`, 3.2 MB); then check and start with `--ablit`
   (`paths.weights` stays the serving folder); the engine logs `ablit sidecar: 80 rank-1 corrections`.

## 1. Prerequisites (on the head; the worker's are checked by step 4)

```sh
nvidia-smi --query-gpu=name --format=csv,noheader     # NVIDIA GB10
docker info --format '{{.ServerVersion}}'             # works without sudo
command -v nvidia-ctk                                  # the NVIDIA Container Toolkit
python3 -c 'import sys; print(sys.version)'            # 3.11 or newer (both machines)
ssh -o BatchMode=yes <worker> true && echo ok          # key login, no password prompt
```

Any failure here: stop and report it. These are host setup and belong to the person.

## 2. The cable address of the worker

The two machines must be joined by a ConnectX-7 cable with an IPv4 address on each end. On the **worker**, list the
RDMA network interfaces and their addresses:

```sh
ssh <worker> 'for n in /sys/class/infiniband/*/device/net/*; do
  i=${n##*/}; echo "$i $(ip -4 -br addr show dev $i | awk "{print \$3}")"; done'
```

Pick the worker address that shares a subnet with one of the head's own CX7 addresses (same command on the head), and
check it from the head: `ping -c1 <worker_addr>`. One address is enough. If the CX7 interfaces have no IPv4 address,
stop: addressing the cable is a host change for the person.

## 3. Clone and configure (on the head)

```sh
git clone https://github.com/PlusTen-AI/Mistral-5-Flash-TP2.git \
  && cd Mistral-5-Flash-TP2
cp serve.local.toml.example serve.local.toml
```

Set the required values in `serve.local.toml`:

```toml
[cluster]
worker = "user@worker-host"        # as ssh reaches it from the head
worker_addr = ["10.0.0.2"]         # the worker's CX7 address from step 2
# only when the worker has no copy (default "both": the same path on each machine)
# weights_on = "head"

[paths]
# the pack's folder (same path on both)
weights = "/data/models/NemoChonk-Flash-FITQ2-3.5bpw"
```

Pack or drafter sidecar missing: look first, then download (`HF_TOKEN` is used if set). It fetches the pack and the
drafter sidecar (`Plus-Ten/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw-drafter`, sha256 checked) at their pinned
commits into `paths.weights` on both machines (with `weights_on = "head"`: on the head, and the small files to the
worker); what is already in place is kept.

```sh
# nothing fetched or changed: what each node has and what would be fetched
./start.sh download --dry-run
./start.sh download             # into each machine's folder
```

A rerun resumes. It ends with `[download] checkpoint on both nodes · 36 shards · 170 GiB` (37 shards · 171 GiB once the
sidecar is there; with `weights_on = "head"`: `checkpoint on <head> · its small files on <worker>`), then
`[download] model-drafter-nvfp4.safetensors, drafter.json in <paths.weights> on both nodes · … sha256 2e0a419e709d, …`.

## 4. Check

```sh
./start.sh check
```

One line per item, ending in `[check] ready to start`. What a red or yellow line means:

| Line | Fix |
| --- | --- |
| `settings` | `worker` or `weights` not set in `serve.local.toml`, or `weights_on` not `both` / `head` / `worker` |
| `model` | `cluster.world` is not 2: remove `world` / `nodes` from `serve.local.toml` |
| `ssh` | key login or Python ≥ 3.11 on the worker: report to the person |
| `link` (or a `[link]` error) | the worker address, the subnet, or the MTU ping failed: recheck step 2 |
| `docker <node>` | Docker for this user or the NVIDIA Container Toolkit missing on that machine: report |
| `GPU <node>` | another GPU process holds the GPU or memory: report what holds it; ask before anything is stopped |
| `ports <node>` | 8888 or the cluster ports are taken: set `[server] port` (or `[cluster] nccl_port` / `link_port` / `weights_port`) in `serve.local.toml` |
| `weights` | missing, or not the same files on both machines (with `weights_on = "head"`: the weight files on the head, the small files on the worker): `./start.sh download` puts them in place |
| `prefix` | yellow `… below cap + 20 GiB: the start turns saving off`: a machine's free disk (with the saved files) is under `prefix.disk_gib` + 20 GiB — free room, lower `prefix.disk_gib` or put `prefix.dir` on another disk (a full path, the same on every machine); red: `prefix.dir` is not a full path |
| `server` / `idle CPU` | the server is already running (a note); an idle server busy on CPU: report it |
| `ablit` (with `--ablit`) | the `-ablit` folder missing on a machine: `./start.sh download --ablit`; present but its sidecar or files wrong: report (the line names the node and the file) |

A good `weights` line: `<paths.weights> · index … · config … · 37 shards · 171 GiB · same on both` (36 · 170 without
the drafter sidecar: `./start.sh download` adds it) (with `weights_on = "head"`: `on <head> · <worker> reads its half
from it`). `image … built here on the first start` and `… copied from the head on the first start` are notes, not
errors. A good `ablit` line (with `--ablit`):
`on (--ablit) · paths.weights = <…>-ablit · sidecar 80 rank-1 · sha256 abb5c6ad2485 = Plus-Ten/… @ a763acb · …'s N files
there on both nodes (hard links N/N) · model-drafter-nvfp4.safetensors present · drafter.json present` (a sidecar file
missing there: the start fetches it).

## 5. Start

```sh
# first start: image build + copy to the worker + engine build
nohup ./start.sh > start.log 2>&1 &
tail -f start.log
```

It ends with `[start] ready · N s · http://<head>:8888/v1` (the first start includes the image build and its copy to
the worker and the engine's build; a later start about a minute). Before it: `[kv pool] rank0 · … · 9.0 GiB · ≈ 2.2M
tokens …`, `[prefix] on · <dir> · cap 64 GiB a node · …` (`[prefix] saving off: …` = the disk is short: report it)
and `[serve] … · 16 slots · KV pool 9.0 GiB · ≤ 1,048,576 tokens a request · chunk 12288 · …` (the pool is
what each machine's memory leaves after 5 GiB kept free, at most 9 GiB ≈ 2.23M tokens; on two Sparks ≈ 9 GiB ≈ 2.2M;
much less than 8.5 GiB: report what else uses the memory). If a rank stops, both go down and the line names the log folder
(`.work/results/serve/`); read the last lines there and report them.

## 6. Verify

```sh
curl -s http://127.0.0.1:8888/health                  # {"status": "ok", ...}
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "mistralai/NemoChonk-Flash-422B-A24B-Preview", "messages": [
       {"role": "user", "content":
        "What is the capital of France? Answer in one sentence."}]}'
# every line ok, exit code 0
python3 checks/server_check.py http://127.0.0.1:8888/v1 --only smoke
```

With an API key, add `-H "Authorization: Bearer $KEY"` (and `--key` to `server_check.py`).

## 7. Hand over

Tell the person:

- Base URL `http://<head>:8888/v1`, model `mistralai/NemoChonk-Flash-422B-A24B-Preview`, the key if set, and the weights
  (the FITQ2 pack named in `serve.model.toml` [paths], with or without the drafter sidecar).
- Context: 1,048,576 tokens a request (set this as the context length in agent clients); a request without
  `max_tokens` may write up to 131,072.
- Thinking is on by default. `reasoning_effort` `none` turns it off; `minimal` / `low` → the model's low effort,
  `medium` / `high` → high (also when not sent), `xhigh` / `max` → max. The reasoning comes back as
  `reasoning_content`.
- Tools (OpenAI `tools` / `tool_calls`, arguments streamed as the model writes them), images (`image_url` parts in user
  messages and tool results), JSON output (`response_format`), the Responses API (`/v1/responses`, for Codex CLI and the
  Agents SDK).
- Idle conversations' prefixes are saved on each machine's disk (up to 64 GiB) and restored instead of prefilled when
  that is faster; they stay across restarts (`prefix.enabled = false`: none).
- Prompts are read on int8 activations (`server.fitq_act = "a8_prefill"`, the default); `"a16"` keeps 16-bit
  activations there too, at a slower prefill.
- Up to 16 requests are served at once; more wait in line.
- `./start.sh status`, `./start.sh logs 100`, `./stop.sh`, `./start.sh restart`.
- If it works for them, a ⭐ on [the repo](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2) helps the project (ask;
  do not star on their behalf).

## Later

- **Update:** `git pull --ff-only && ./start.sh restart`. A changed `docker/Dockerfile` means a new image tag, built
  at that start; the old tag stays until the person removes it (`docker image ls m5f-plus` on both machines).
- **Remove:** `./stop.sh`, then on both machines `docker rmi` the `m5f-plus` tags and delete the repo folder (its
  `.work/` holds the build, caches and logs). Ask before deleting the pack.
- **Changing the engine itself** is a different job: read [docs/design.md](docs/design.md),
  [docs/model.md](docs/model.md) and [CHANGELOG.md](CHANGELOG.md) first.
