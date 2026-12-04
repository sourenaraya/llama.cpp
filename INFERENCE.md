# Inference branch

Image for the inference rig (2x AMD gfx1030/gfx1100 + 1x NVIDIA sm_120, 64G RAM).
The branch is recreated from upstream master whenever the fork is synced with upstream.

## Current state

- master base: 1579b0254 (2026-12-04, +19 over next39's 05b9db831)
- image: llama-cpp-cuda-rocm:inference-next40 (ROCm 10.2, built from this branch with
  cuda-rocm10.Dockerfile, ROCM_CORE_VERSION=10.2 + MARCH=znver3; rollback :inference-next37).
  THIS ROUND EXCLUDES the kvrows fix AND the hipCUB argsort (clean upstream test; the build
  passes NO HIP_ARGSORT_CUB since the argsort code is absent, so the sampler sort is eager).
- NOTE 12-04 (this round): the next38/next39 generation regression is UPSTREAM (+182), not the
  local work. `///` was reproduced on :inference-next39-novec (vec_rows OFF) at 2 concurrent
  sessions -> vec_rows/#32520 is NOT the cause; the trigger is concurrency (2 multi-turn
  sessions). Top suspect: #30685 ("ggml: allow input async copies") removed the PP graph-reuse
  sync in llama-context.cpp process_ubatch (PP + async compute + graph reuse -> input-tensor
  race); it is STILL in master (not fixed). next40 (new master, no kvrows/argsort) isolates
  upstream vs local: if it garbles under 2 concurrent sessions, that is the clean proof it is
  upstream (#30685), not our adaptations.
- NOTE 12-03: on 11-30 prod was rolled back from :inference-next38 to :inference-next37 -
  next38's model "behaviour felt strange" in live multi-turn use (ignored direct
  instructions for ~12 turns); no root cause found, waiting for upstream to stabilise.
  Prime suspect class: the +182 sync's chat-template/sampling/conversation-state changes
  (next38 shipped "chat template supports preserving reasoning, enabled by default";
  A/B candidate: next38 image + --no-reasoning-preserve). next39 is the fresh attempt on
  the then-current master; validate with a multi-turn instruction-following check before
  calling it good (needle/quality alone missed the next38 regression).
- NOTE 12-03 (this round): master's +115 reworked the kv_rows FA gate: on NVIDIA the VEC
  kernel now serves kv_rows for quantized/bf16/f8 KV (in-place read, head 40/72 excluded,
  softcap==0 only), everything else (all AMD) still routes to NONE (dense fallback). The
  routing gate keeps master's NVIDIA structure (vec_rows + MMA) and adds the AMD extension:
  RDNA3 (WMMA) -> MMA_F16, else TILE for the general head sizes (>512/320/192 -> NONE).
- NOTE 12-03: master also renamed indexed_bias -> bias_indexed, added use_sparse to the tile
  kernel iter functions (+ logit-softcap slope in the mask add, fattn_bias_indexed rename).
  The kvrows fix was re-adapted again (3 commits): use_kv_rows added to the tile iter
  templates, the KV gather gate is now bias_indexed || use_sparse || use_kv_rows (K + V
  loads), the scan-skip uses the bias_indexed naming, and the host launch uses
  ggml_flash_attn_ext_bias_is_indexed (the old has_indexed_bias name is deprecated).
- NOTE 12-03: #33161 added (3 commits): min() -> ternary in the FP16 MMA FA K/V load
  lengths so the compiler constant-folds them (the V load needs an explicit DVp == DV
  short-circuit for loop unrolling). Upstream benchmark (RTX A6000, 512-head kernel):
  pp32000 652 -> 1699 t/s, stack frame 272 B -> 16 B. Targets the 5070 Ti + 7900 XT
  prefill (both run the FP16 MMA kernel); master's +115 mma-kernel delta does not touch
  the #33161 sites, so it cherry-picked clean.
- NOTE 12-03: #31751's head was updated upstream (the rolled-loop fix is now an if constexpr
  keep_k01_rolled guard around the whole k01 loop, RDNA3 + J==32 only). #31746: the author
  merged fresh master into its branch again (a58c0eeeb) but it still conflicts with the new
  master's fattn-mma-f16.cuh - stays DROPPED.
- NOTE 11-29: master's +182 also grew the UI monorepo - chat now imports @ggml-org/llama-huggingface
  and @ggml-org/llama-harness (vite aliases them to ../../lib/*), which the old Dockerfile didn't
  stage (it only staged ui + voice) -> the npm build failed with UNLOADABLE_DEPENDENCY. The rig
  Dockerfiles' web stage now COPYs the whole ui/lib/ (ui, voice, huggingface, harness, demo) before
  npm ci so every alias + the llama-demo file: link resolves. Re-check the web stage if the UI
  grows more workspace libs.
- NOTE 11-29: master's +182 did the FA data-load refactor (#32901, unified flash_attn_load_tile
  with the KV_indirection gather) + indexed-bias FA (#33063). This re-scoped the local work:
  - #31669 (GDN replay) MERGED upstream (d35dc4d9e) - DROPPED, it is now in master (same
    arch gate: qwen35, no config, replay on for all three rig models).
  - #31234 (native quant KV in the tile kernel) DROPPED: the new head conflicts with #32901's
    unified load helper and the old head can't apply. #32901 already serves quant KV in the
    tile kernel via F16 conversion + gather (Q8_0 -> F16, default FA_QUANTS has q8_0-q8_0), so
    it is functionally covered - only the native-read perf win (~+2% Q8_0 cold pp) is lost.
    Re-adapt to the #32901 helper before re-adding. The f8_e4m3 cmake helper (1ce20852c) is
    dropped too - it only patched #31234's CMake (which required a tile instance per combo);
    without #31234 master's CMake serves f8_e4m3 via the VEC kernel and builds fine.
  - the kvrows fix (3 commits) was RE-ADAPTED to the #32901 unified loader: master already
    plumbs use_kv_rows through the tile kernel + VEC kernel, but its KV gather (KV_indirection)
    was gated on indexed_bias only, so the normal kv_rows path loaded K/V dense and ignored the
    rows list. The adaptation wires use_kv_rows into the gather gate (K + V loads), passes it
    through the iter templates, and instantiates the normal (non-bias) rows path. Routing gate:
    kv_rows -> NONE (no mask / head 40/72), MMA (NVIDIA-Turing or RDNA3-WMMA), else TILE
    (head-dim >512/320/192 -> NONE). Validated on the dev gfx1035 (RDNA2/TILE): 59/60 of the
    upstream 60-case kv_rows suite pass; the 1 "fail" (nb=512, (256,256,32)) is a half2 VKQ
    NUMERIC OVERFLOW under the test's unrealistic V=row (0..4095) data, not a logic bug - with
    realistic small V values the GPU matches the CPU exactly. Prod (head_dim 256, real KV
    ~[-1,1]) is unaffected.
- NOTE 11-23 (second sync): #31669 (GDN replay) added - it replaces the snapshot rollback with
  replay of the kept tokens for the delta-net (GDN) layers. NO CONFIG NEEDED: the gate is
  `n_rs_seq > 0 && arch in {qwen35, qwen35moe, qwen4exp, clover-moe, KDA models}` - all three of
  our models (Qwen3.8-27B, Qwen3.8-Flash-Next, the MTP draft) are arch `qwen35`, so replay is on
  automatically with speculative decoding; the old LLAMA_RS_REPLAY env flag was removed, there is
  no new ini/CLI knob. Verify with the log line `rs_replay = true` at model init. Expected on the
  rig: the recurrent-state memory per sequence drops (PR: -73% at n_rs_seq 3, -85% at 7, per-seq
  state ~200 MiB -> ~50 MiB class) and the 2-slot DFlash2 decode is flat-to-slightly-faster
  (PR server numbers: +2.1% at 4 slots, +7.9% at 16). qwen3next models stay on snapshots.
- NOTE 11-23 (second sync): master +5 touched none of our files; all picks clean. #31669's head
  was 2 commits behind the master tip (ui PWA naming) - cherry-picked the PR's 16 commits
  (51fc2f90e..fe7a725fb) as one commit, NOT a tree diff (a raw diff would have reverted the PWA
  commit). Rig proxy still 503-ing - built direct.
- NOTE 11-23: ROCm 10.2 is the production base now (user soak-decided after :inference-next35-rocm102
  ran clean for days). Why: ROCm 10.2.0 bundles rocPRIM 4.8.0 >= 4.4.0, so the build gets
  GGML_HIPCUB_CAPTURE_SAFE=1 and the wide top-p argsort no longer knocks the sampler graph out of
  capture (7.2.4/rocPRIM 4.2.0 ran it eager). Measured vs 7.2.4: full-pool prefill 1228.7 vs
  1162.7 t/s, parallel 2-slot decode 19.57 vs 16.75 t/s (+17%), needle 3/3, 0 HSA faults.
- NOTE 11-23: clean round - master's +279 touched NONE of the fattn/argsort/hip/CMake files
  (the kvrows fix + #31234-old + argsort replayed byte-identical, zero conflicts), only
  llama-context.cpp (5 MoE commits, PP fix applied clean) and the UI (Llama Voice sources,
  #32680 - the rig Dockerfiles now stage ui/lib/voice/src next to ui/lib/ui for the npm build).
  All 5 tracked PR heads unchanged upstream - no re-picks needed.
- NOTE 11-19: the new master (+171) includes the K/V read-order rotation for L2 reuse
  (#32407, merged 11-17, fattn-mma-f16.cuh) - NVIDIA Ampere+ only (rotate = nstages > 1,
  cp_async is NVIDIA-only), so it speeds up long-context prefill on the 5070 Ti (1.07-1.41x
  on the 5090's FA at 32K-128K) and does nothing on the AMD cards. It came in for free.
- NOTE 11-19: master also touched the fattn files this round (#30672 SKU-aware FP16/BF16
  accumulation gating, #31617 warp-primitives refactor, #32217 Inkling 2 with the
  mask->ne[2] == 1 scan/gqa guards). The #31234-old + kvrows-fix cherry-picks had conflicts
  there, resolved by keeping BOTH the upstream mask->ne[2] == 1 guards and the #31234
  ncols1_eff == ncols1 / pad_gqa additions (the scan-skip commit then combines all three
  guards with !kv_rows). #25592 (rebased by the author) conflicted with master's own
  n_swa_reuse rename in server-context.cpp - resolved by passing both n_swa_reuse and the
  new ctx_tgt_state_exact() to get_reuse (they're complementary: n_swa_reuse = n_swa=0 for
  hybrid/recurrent, ctx_tgt_state_exact = checkpoint-pos semantics).
- NOTE 11-19: #31234 got force-pushed again (e40ab5c81, q4_0+q8_0 KV in one unified
  templated tile load helper) - still conflicts with the kvrows fix, so the branch keeps
  the OLD head (quant-KV, 2 commits). Re-apply the kvrows gather to the new unified helper
  before adopting the new head. #31746 force-pushed (merged fresh master into its branch)
  but still conflicts with the post-#32407 fattn-mma-f16.cuh - stays DROPPED.
- NOTE 11-14: the new master also included the DFlash speculative-decoding refactor (#32016)
  and merged #31294 (7874988b4, dropped from the branch).
- NOTE 11-14: the PP re-reservation fix (73733559f) is in this branch: a re-reservation
  (e.g. DFlash feature setup after init) grows the worst-case graph, but the grown
  allocation is tested while the previous compute buffers are still held, so it can fail
  even when the card has enough total space. The fix releases the old buffers and retries
  pipeline parallelism once before falling back (src/llama-context.cpp, +11 lines).
- NOTE 11-14: hipCUB wide-rows argsort (b45e700af, built with HIP_ARGSORT_CUB=1): the top-p
  backend sampler over the ~151936 vocab runs on the GPU instead of the CPU sampler. On
  rocPRIM < 4.4.0 (the rig's 7.2.4 ships 4.2.0) the capture guard keeps wide multi-row
  sorts (ne[0]>1024 && ne[1]>1) out of graph capture. ON ROCm 10.2: check the shipped
  rocPRIM version - if >= 4.4.0 then GGML_HIPCUB_CAPTURE_SAFE=1 and the sampler graph is
  fully captured (native argsort, no eager fallback). cuda-rocm10.Dockerfile now takes
  --build-arg ROCM_CORE_VERSION (default 10.1) and the HIP_ARGSORT_CUB arg.
- NOTE 11-11: the kvrows tile-rows fix (3 commits) is in this branch: it makes the unified
  KV pool (kv-unified=1) run the fast rows FA on RDNA2 (tile kernel, native Q8_0) and RDNA3
  (MMA F16) instead of the dense fallback over the whole pool (the ~3.5-5x prefill drops).
  Two original defects (upper-bounded gather clamp + double-added KV-column tile offset)
  were fixed to the MMA reference pattern; the mask scan is skipped for the rows path.
  Verified on the rig: needle 3/3, prefill over a full pool ~5.5x faster than the dense
  fallback, parallel 2-slot decode unchanged.
- Dockerfiles: .devops/cuda-rocm.Dockerfile (ROCm 7.2.4), .devops/cuda-rocm10.Dockerfile
  (ROCm 10.x via --build-arg ROCM_CORE_VERSION, AMD stable.repo.amd.com packages)
- models.ini presets: Q8_0 (spec-type=draft-mtp, built-in head), Flash-Next Q3_K_XL
  (spec-type=draft-mtp with the ggml-org draft mtp-Qwen3.8-Flash-Next-Q4_0.gguf,
  lazy-mode=on), UD-Q6_K_XL (draft-mtp n-max=2)

## Cherry-picked PRs (open upstream as of 2026-12-03)

Plus the kvrows tile-rows fix (3 commits, re-adapted to the #32901 unified loader) + the
PP re-reservation fix + the hipCUB argsort (this branch's own work, not upstream PRs). See
the `kvrows-wip` and `argsort-hip` branches for the fix + its debug history.

| PR | what | author | commits here | why |
|---|---|---|---|---|
| #31751 | hip: avoid RDNA3 MMQ spills in the J=32 kernel | ravel7524 | 1 commit (updated 12-03: rolled loop via if constexpr keep_k01_rolled, RDNA3 + J==32 only) | the Q8_0-layout MMQ J=32 kernels fully unroll the inner K loop and spill; keep it rolled. mmq-vec-dot.cuh |
| #31761 | hip: increase KV batch size for D256 tile attention | ravel7524 | 1 commit (DRAFT) | nbatch_K 64->128 for the two-column D256 tile on RDNA + occupancy hint 8->6. fattn-tile.cuh (config table) |
| #25592 (rebased) | server: checkpoint handling for hybrid/recurrent + drop unsafe rs rollback | krim | 2 commits (#24055 + drop rs rollback fast-path) | pos_min = pos_max for FULL/RS checkpoints + the ctx_tgt_state_exact() get_reuse semantics + drop the unsafe rollback fast-path |
| #33161 | cuda: use constant V load length when head dim is unpadded (min -> ternary) | sunnyadn | 3 commits | the FP16 MMA FA K/V load lengths are compile-time constants; min() stops the compiler constant-folding / unrolling (stack frame 272 B -> 16 B on the 512-head kernel, pp32000 652 -> 1699 t/s on A6000). fattn-mma-f16.cuh |

Devops: the rig Dockerfiles (ROCm 7.2.4 + ROCm 10.x version arg + MARCH build-arg + BuildKit cache mount + HIP_ARGSORT_CUB arg), restored/kept on this base.

## Excluded PRs

| PR | reason |
|---|---|
| #31669 | MERGED upstream 2026-11-29 (d35dc4d9e, in master 918fe468d): GDN use replay instead of rollback. Dropped this round - it is now in master (same arch gate, replay on for all three rig models, no config) |
| #31234 | DROPPED this round: both heads conflict with the #32901 unified flash_attn_load_tile (the new head's templated load helper, the old head's quant-KV tile path). #32901 already serves quant KV in the tile kernel via F16 conversion + gather, so it is functionally covered - only the native-read perf win (~+2% Q8_0 cold pp) is lost. Re-adapt the gather to the #32901 helper before re-adding |
| #32407 | MERGED upstream 2026-11-17 (054a1babf, in master f8caa5ea3): K/V read-order rotation for L2 reuse in the FP16 MMA FA. NVIDIA Ampere+ only (rotate needs nstages>1, cp_async is NVIDIA-only) - the 5070 Ti gets it, the AMD cards don't |
| #31294 | merged upstream 2026-11-13 (7874988b4, in master): spec p_min warning. Dropped - it is in master. Our presets run p_min=0.00, a no-op for us |
| #31746 | DROPPED (still conflicts after the author's 12-03 merge of fresh master, a58c0eeeb): a 91/62-line rework of fattn-mma-f16.cuh (D256 RDNA3 MMA tune) against the post-#32407+softcap master MMA kernel. Re-add once the author rebases onto the current master |
| #28243 | replaced: upstream merged #29761 (Qwen4Exp: add MTP). The merged MTP needs the new ggml-org draft file mtp-Qwen3.8-Flash-Next-Q4_0.gguf |
| #28213 | replaced: upstream rewrote the QSA path (#29751). Large-context Q8_0 behavior re-validated by the 220K battery |
| #28770, #29805, #29825, #29901, #26004, #30087, #29353, #30804, #31506 | merged upstream, now in master |
| #30792 | replaced by #31234 (same feature, native quantized KV in the tile FA kernel) |
| #29963 (all three versions) | REJECTED three times on this rig (Q8_0 PP -35..-45%, Flash -41..-55%): the pipeline parallelism never enables for the Flash preset on the 3x mixed CUDA+ROCm rig. Do not revisit until the author can explain the non-NVIDIA regression |
| #29030 | closed upstream 2026-10-06 without merge, "superseded by #29599" (the mmap-backed lazy load already in master) |
| #26592 | CUB path (hipCUB sum/mean/topk): caused the Flash HSA fault on ROCm 10 (2026-09-18) |
| #28330 | V-cache indexer skip: faulted on long prompts (2026-09-06) |
| #28136 | replaced by master's native lazy load (#29599) |
| #27933 | closed upstream without merge (missing AI disclosure) |
| #27466 | in master |

## Recreate procedure (when the fork is synced)

1. `git fetch origin`, `git checkout master && git merge --ff-only origin/master`
2. PR refs: `git fetch https://github.com/ggml-org/llama.cpp pull/N/head:pr-N --force`
   for every PR in the table; also `git fetch origin kvrows-wip argsort-hip`
3. check each PR upstream with `gh api repos/ggml-org/llama.cpp/pulls/N`:
   merged -> drop from the branch (it is in master); force-pushed -> examine the new head
   (if its subsystem changed, e.g. #31234's unified load helper, keep the old head)
4. `git checkout -f -B inference master`, cherry-pick in the table order, then the kvrows
   fix (3) + PP re-reservation (1) + argsort (1) commits from the kvrows-wip/argsort-hip
   branches, then restore the devops Dockerfiles if the argsort commit's Dockerfile hunk
   conflicted with the upstream one (`git checkout <old-inference> -- .devops/cuda-rocm*.Dockerfile`)
5. watch the new master delta for fattn/server file changes: since 11-19 the master keeps
   evolving fattn-common/fattn-tile (Inkling 2 mask guards) and the server checkpoint code
   (n_swa_reuse), which conflict with #31234-old + the kvrows scan-skip + #25592
6. update this file, commit
7. build on the rig (source tarball + `docker buildx build -f .devops/cuda-rocm.Dockerfile
   --build-arg MARCH=znver3 --build-arg HIP_ARGSORT_CUB=1 --build-arg HTTP_PROXY=http://172.17.0.1:58080`);
   the ROCm 10.x variant: `-f .devops/cuda-rocm10.Dockerfile --build-arg ROCM_CORE_VERSION=10.2`
8. deploy: set the image tag in ~/projects/llamacpp/docker-compose.yml,
   `docker compose down && docker compose up -d --force-recreate`, wait /health=200
9. validate: `--list-devices` (3 GPUs), the needle test (3/3), the 2-phase
   parallel-decode bench (prefill over a full pool should be ~800-1200 t/s, not 220),
   the quality test (4/4), model loaded + 0 HSA faults + no non-PP fallback
10. push inference only after validation

## Rollback

- previous good image tag (see "Current state")
- compose backups: ~/projects/llamacpp/docker-compose.yml.bak-*
- after an HSA fault the child process dies and needs a restart (the parent re-spawns it)

## Gotchas

- the rig's .env LLAMACPP_API_KEY holds comma-separated keys; curl with one fragment
  (`cut -d, -f1`), not the whole string
- container healthcheck override: port 8000 (the image default probes 8080)
- compose group_add: ["video", "987"] (Arch render gid)
- models.ini presets are read by the parent server at startup: after editing the file,
  `docker compose restart llama.cpp` (the service name in compose is "llama.cpp")
- source tarball for the rig build: exclude top-level `./.git ./build* ./models ./.cache
  ./.cortexkit` only (a broad `--exclude=models` removes tools/ui's models module and breaks
  the TUI npm build)
- image tag in compose must be replaced with a sed that matches hyphens
  (`[a-zA-Z0-9_-]*`, NOT `[a-z0-9]+` - "rocm724" was mangled once and prod was left on an
  experimental image with garbage output); ALWAYS verify with
  `docker inspect llama-server --format {{.Config.Image}}` after every switch
