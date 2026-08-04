Browser RL on live web pages
============================

GRPO on a **real browser driving real websites**: Qwen3-8B, verl async vLLM
rollout, a `NVIDIA NeMo Gym <https://github.com/NVIDIA-NeMo/Gym>`_ resources
server that owns the browser sessions, WebVoyager tasks, and an LLM judge that
returns a binary reward from the final page state.

This is the interactive counterpart to the text environments in the parent
``nemo_gym`` recipe: every step is an actual click, keystroke, or navigation on
a public website, so roughly 87% of wall-clock is browser and judge latency
rather than GPU compute.

Validated run (2026-07-21, 16xH100, 60 steps, 3840 trajectories):

======================================  =======
Metric                                  Value
======================================  =======
reward mean, steps 1-10                 0.105
reward mean, steps 11-50                0.280
reward mean, steps 51-60                0.289
whole-run mean                          0.252
positive-reward trajectories            969 / 3840
all-zero-reward steps                   0 / 60
======================================  =======

A local-Chromium control run reproduces the shape (0.145 -> 0.272), so the
increase comes from the recipe and not from a particular browser backend.
Expect ~0.1 for the first few steps, a climb to a ~0.25-0.30 plateau by step
15-20, and large per-step variance (1 to 40 positives out of 64) — read the
trend, not single points.

Required ``verl`` version
-------------------------

See `REQUIRED_VERL.txt <REQUIRED_VERL.txt>`_.  **This recipe pins its own verl
commit and ships its own container**; it does not share the vLLM 0.17.0 image or
the verl pin of the parent ``nemo_gym`` recipe.

Requirements
------------

- 8xH100-80GB (default) or 2x8 for the validated 16-GPU geometry.  Budget
  ~300 GB disk per run: one checkpoint is ~92 GB and 60 steps keeps three.
- Docker + NVIDIA container toolkit.
- ``Qwen/Qwen3-8B`` weights.
- A browser backend.  Either a local Chromium (no credentials) or a cloud
  browser provider; the resources server talks CDP to both.
- An OpenAI-compatible endpoint for the judge.  The validated run used
  ``deepseek-v4-flash``; any comparable model works, but changing the judge
  changes the reward distribution and therefore the curve.

Quickstart
----------

**1. Build the image**

.. code-block:: bash

    docker build -f nemo_gym/browser/Dockerfile -t verl-browser:local nemo_gym/browser

**2. Credentials**

.. code-block:: bash

    cp nemo_gym/browser/secrets.env.example nemo_gym/browser/secrets.env
    chmod 600 nemo_gym/browser/secrets.env
    $EDITOR nemo_gym/browser/secrets.env

**3. Start the environment server**

.. code-block:: bash

    python3 nemo_gym/browser/resources_server.py --host 0.0.0.0 --port 8080

**4. Train**

.. code-block:: bash

    MODEL_PATH=/models/Qwen3-8B NNODES=2 bash nemo_gym/browser/submit_browser.sh

Defaults are the validated configuration.  When reproducing the reference
curve, change nothing.

**5. Read the results**

- TensorBoard scalar ``critic/rewards/mean``.
- Per-trajectory detail in ``<run>/rollouts/`` (JSONL, score field ``score``).
- Judge input/output audit in ``<run>/audit/judge_io.jsonl``.
- ``verify_rollout_groups.py`` runs at the end and fails if any 8x8 GRPO group
  lost members.

Two things that look like failures and are not
----------------------------------------------

- A step where all 64 trajectories score 0 (or all 1) has zero within-group
  advantage and therefore ``grad_norm=0``.  That is correct behaviour for a
  zero-variance step, common in the first few steps of a base model.
- Occasional session-cleanup timeout warnings at the end of a rollout wave do
  not affect trajectories or scoring.

Relationship to the NeMo Gym browser environment
------------------------------------------------

`NVIDIA-NeMo/Gym#1865 <https://github.com/NVIDIA-NeMo/Gym/pull/1865>`_ adds a
general-purpose interactive browser environment to NeMo Gym: browser
primitives (navigate / click / type / observe / finish), a pluggable
Playwright or cloud backend, and session handling.

This recipe holds what is specific to *training on* that environment — the
observation format, the judge reward, the WebVoyager task set, the agent loop,
and the GRPO configuration.  ``resources_server.py`` here is the
WebVoyager-specialised server used for the validated run; it is expected to
converge onto the upstream NeMo Gym environment once that PR lands, at which
point this recipe keeps the training-side pieces and points ``config_paths`` at
the upstream environment instead.

Environment failures must not become training signal
-----------------------------------------------------

A live browser fails for reasons that have nothing to do with the policy:
session resets, ``/close`` transport failures, an unreachable judge.  Upstream
GRPO cannot distinguish those from a policy that simply did badly, so an outage
depresses the group mean and *inflates* the advantage of whichever trajectories
survived it.

The recipe separates the two in three layers:

1. Infrastructure failures re-sample the whole episode with a fresh session
   (``LEXBROWSER_ENV_FAILURE_RETRIES``, default 1).
2. Samples still invalid after the retry are flagged
   ``lexbrowser_invalid_sample`` and their responses are fully loss-masked.
3. ``adv_estimator.py`` computes group mean/std over valid samples only.
   Invalid samples get advantage 0; a whole group is dropped when fewer than
   ``LEXBROWSER_GRPO_MIN_VALID_PER_GROUP`` (default 2) valid samples remain, or
   when the invalid fraction exceeds ``LEXBROWSER_INVALID_GROUP_MAX_FRACTION``
   (default 0.25).

The signal is the **explicit flag**, never an all-zero ``response_mask``: a
policy that emits a stop token immediately also produces a zero-token response,
and that is a real policy outcome whose reward 0 belongs in the baseline.
Unit tests: ``tests/test_adv_estimator.py`` (8 cases, no verl install needed).

Session lifecycle and quota
---------------------------

Hardening added after a real incident: a training run lost steps 61-80 to
``ERROR_ENVIRONMENT_BROWSER_RESET`` because the environment server kept
registering sessions after the trainer had given up on them, while timeout
retries amplified concurrency on the provider side.

**Invariant: sessions visible to the provider never exceed**
``LEXMOUNT_MAX_CONCURRENT_SESSIONS`` **at any instant.**  A slot is taken when
the create request is issued, stays taken for an abandoned create until the late
session is closed, and is not returned until the close is confirmed.

=========================================  =======  ======================================================
Variable                                   Default  Constraint
=========================================  =======  ======================================================
``LEXMOUNT_MAX_CONCURRENT_SESSIONS``       64       = trajectories per step (8 tasks x 8); keep account quota above it
``LEXMOUNT_SESSION_CREATE_ATTEMPTS``       2        creates per ``/reset``, exponential backoff
``LEXMOUNT_RESET_TOTAL_BUDGET_S``          110      server-side wall clock per ``/reset``; **must be below** the trainer-side timeout (120) or abandoned resets leave orphans
``LEXMOUNT_RESET_CIRCUIT_COOLDOWN_S``      60       cooldown after the reset breaker trips (<20% success over the last 32)
``LEXMOUNT_SWEEP_INTERVAL_S``              60       orphan reconciliation; **requires a dedicated account** — set 0 when sharing one
``LEXBROWSER_JUDGE_REQUEST_TIMEOUT_S``     45       judge runs after the session is released
``LEXBROWSER_EXECUTOR_WORKERS``            auto     default pool is ``min(32, cpu+4)``, below 64-session concurrency
=========================================  =======  ======================================================

``/close`` is idempotent: finished results are replayed from cache and an
in-flight close is joined by the retry rather than duplicated, so a trainer-side
timeout retry still retrieves the real score.  ``/health`` exposes
``live_sessions``, ``unconfirmed_closes``, ``leaked_sessions``,
``sweeper_reclaimed`` and ``reset_circuit_open`` — worth scraping during a run.

Patches applied to verl
-----------------------

``patches.py``, applied through ``sitecustomize.py`` so they also reach Ray
worker processes (``submit_browser.sh`` puts this directory on ``PYTHONPATH``):

1. **Process-group timeout.** PyTorch's implicit Gloo timeout is 30 minutes; a
   ~92 GB sharded checkpoint written through shared storage can exceed it and
   kill the job.  Default raised to 7200s, overridable with
   ``VERL_PROCESS_GROUP_TIMEOUT_SECONDS``.
2. **Two crashes in** ``AgentLoopOutput.as_dict``, both reachable only from
   agentic rollouts: ``rm_scores[-1] = reward_score`` raises on a zero-token
   response, and ``output["extra_fields"]`` raises when an agent loop returns
   none.
3. **GRPO advantage routing** to the env-invalid estimator whenever the batch
   carries the flags.  Batches without them keep upstream GRPO exactly.

Patch 2 replaces a whole upstream method, which is why ``REQUIRED_VERL.txt``
pins a commit rather than tracking ``main``.  Patches 1 and 2 are upstream bug
fixes and are being proposed against verl separately; when they land, this file
shrinks to patch 3.

Layout
------

============================  ====================================================
Path                          Contents
============================  ====================================================
``agent_loop.py``             ``lexbrowser_tool_agent`` loop + ``BrowserTool``: observation format, transcript rendering, answer extraction
``resources_server.py``       NeMo Gym resources server: browser sessions, judge reward, lifecycle hardening
``adv_estimator.py``          env-invalid GRPO advantage estimator
``patches.py``                verl runtime patches; ``sitecustomize.py`` applies them everywhere
``build_data.py``             rebuilds the 168-task set and parquet, verifying every hash in the manifest
``prepare_data.py``           tasks.jsonl -> verl parquet
``configs/``                  tool schema
``data/webvoyager-clean/``    task set + ``MANIFEST.json`` hash chain
``submit_browser.sh``         training launcher (defaults = validated run)
``verify_rollout_groups.py``  post-run check that no GRPO group lost members
``smoke_lexmount_cdp.py``     one real session + CDP + page fetch, for credential checks
``tests/``                    advantage-estimator unit tests
============================  ====================================================

Provenance
----------

====================  =========================================================
Item                  Value
====================  =========================================================
Validated run         2026-07-21, dual-backend control (cloud browser vs local Chromium), 60 steps each
verl                  0.9.0.dev0, commit ``30119a253087bff86c12d329d2d8dd43c589705f``
vLLM                  0.18.0
transformers          5.3.0
NeMo Gym              v0.2.1, commit ``27e921137042dcdb8a39c7169128619b9108074b``
Policy                ``Qwen/Qwen3-8B``
Judge                 ``deepseek-v4-flash`` over any OpenAI-compatible endpoint
Data                  webvoyager-clean, 168 tasks, hash chain in ``data/webvoyager-clean/MANIFEST.json``
====================  =========================================================
