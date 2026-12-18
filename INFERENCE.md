# Inference branch

Image for the inference rig (2x AMD gfx1030/gfx1100 + 1x NVIDIA sm_120, 64G RAM).
The branch is recreated from upstream master whenever the fork is synced with upstream.

## Current state

- master base: 5031a89f5 (2026-12-18, +28 over next50's 77d428cd1)
- image: llama-cpp-cuda-rocm:inference-next51 (ROCm 10.2, built from this branch with
  cuda-rocm10.Dockerfile, ROCM_CORE_VERSION=10.2 + MARCH=znver3; rollback :inference-next50).
  Patch set: next50's 10 picks (#31761, #25592 x2, PP re-reservation, test follow-up,
  ppsync re-add, prompt-clear cell sync, PR #34389 commit 1, tile rows gather, PR #33992)
  + PR #34174 (file-backed QSA K/V cache, --kv-offload-dir) x5. NO hipCUB argsort.
- NOTE 12-18 (this round): master's +28 reworks the server scheduler (#32358 shared-prefix
  parallel serving) and the mma fattn kernel (#33180 threads a bias_indexed template param
  through the same signatures PR #33992 threads use_kv_rows through). Both conflicts are
  unions, no semantics lost:
  - #33992 re-port: unified kernel/process_tile/case templates carry BOTH bias_indexed and
    use_kv_rows; master's new KV_indirection ifdef (TURING_MMA_AVAILABLE -> true) gains
    `|| use_kv_rows` at the process_tile site; the rows-aware get_kernel dispatch from #33992
    stays, now passing bias_indexed through. fattn.cu: master added an MLA DKQ=576 guard and
    reworked indexed-bias routing; our kv_rows routing block merged byte-identical to the
    validated next50 (diff vs next50 = master-only paths). Syntax-checked via hipclang
    -fsyntax-only (gfx1035): clean.
  - #25592 commit 1 conflicted in server-slot-sched.h (master added get_shareable_prefix
    next to get_reuse): union - 5-arg get_reuse (with ckpt_exact) + master's new method.
  - #34389 commit 1 vs async_serve: same union as next50 (instances[idx][0] + async_serve).
  - PR #34174 (user-requested, file-backed QSA K/V via mapped file + CPU-side row gather,
    --kv-offload-dir; NOT the #33774 zero-copy dead end, different mechanism): master's
    #33007-era QSA restructure collides with the PR base (build_qsa_sel gained a sel_rows
    output and split into build_qsa_sel_no_mem/build_qsa_mask). Resolution keeps master's
    structure as the trunk and adds the PR's gather path as a gated branch: gather flag
    null-inp guarded (master added a no-memory path where inp can be null), gate extended by
    the PR's own commit 3 from single-token to few-token (n_tokens*n_sel < n_kv) +
    single-stream only; gather_rows/gather_mask threaded through build_qsa_mask, which master
    split into its own function after the PR base (fixup commit). Default prod behavior
    unchanged: the gather path only fires for file-backed layers (layer_in_file).
    Syntax-checked via g++ -fsyntax-only: clean.
- NOTE 12-17: master's +67 touches NONE of the fattn/graph files, so every
  kvrows pick and the tile rows gather carry over BYTE-IDENTICAL to next49. Highlights:
  #33695 DFlash2 fix for Qwen4-35B-A3B (runtime hunks in llama-context.cpp/qwen4exp.cpp/
  speculative.cpp - our resident model's drafter), moe-cache rework (+663 lines: MUL_MAT_ID
  optimization, expert-bank dedup, per-device binding), ggml-cuda mmvq/quantize/ssm-conv
  changes, server disk cache #32303 (opt-in --cache-disk, default OFF - no prod behavior
  change), version bumps 1.2.0 / ggml 1.3.0.
  - #31751 MERGED in a REDUCED form (b06819177: +5 lines, the k01_unroll constexpr guard;
    our pick was +69/-21 from the older PR head) -> pick DROPPED, master's version is in-tree.
  - One conflict: #34389 commit 1 vs master's new ggml_cuda_internal_async_serve call after
    the chunk launch (master serves host callbacks while the next chunk instantiates). The
    mechanisms are orthogonal - master still keeps ONE executable per chunk slot, so it does
    NOT fix the alternating-topology reinstantiation this pick targets -> KEPT as a union:
    launch graph->instances[idx][0] (pick's 4-per-chunk shape) + master's async_serve after.
  - The get_reuse test follow-up applied clean this round: master's +717 test-backend-ops.cpp
    lines don't touch get_reuse (the follow-up lives in test-server-component.cpp, all call
    sites 5-arg). ppsync verified at the graph-reuse site; prompt-clear sync verified present.
- NOTE 12-16: master's +133 is a big FA restructure (#34725 common.cuh header
  split, #34513 instantiation dedup) plus four merges that replace picks from previous rounds:
  - #33161 MERGED (4a32c88fe, single squash incl. the reviewer suggestion) -> our 3 picks DROPPED.
  - #31234 MERGED (fe1563f36: native q4_0/q8_0 K/V tile kernels, RDNA3/4 preference gate) ->
    the other session's native q8_0 RDNA2 commits are SUPERSEDED and DROPPED: master's
    flash_attn_load_tile_dequant is a superset of their loader (q4_0 too), can_use_quant has no
    arch gate (HIP excludes only sparse-eligible shapes, the former #1427 concern), and prod's
    RDNA2 head-256 q8_0 shapes already go native without any gate change (decode nb=1 -> VEC
    reads q8_0 natively; prefill nb>=64 falls through to the tile kernel with need_f16_K=false
    -> native Q8_0 instance). The shall_use_quant preference gate stays RDNA3/4-only:
    extending it to RDNA2 would only change unmeasured mid-size shapes (ncols 4-32), not prod's.
  - #34597 MERGED (mask-scan sequence-stride OOB fix via fastmodulo) -> our scan-skip pick is
    OBSOLETE and DROPPED (it worked around exactly that OOB); master's `|| kv_rows` force-scan
    is intentional (rows lists ending with padding) and now in-bounds.
  - #31761 CLOSED unmerged but NOT superseded (master still ships nbatch_K=64 for the D256
    columns) -> KEPT, resolved against the new type-prefixed config table (occ 8->6, nbatch_K
    64->128 for the ncols2 row).
  The tile rows gather was re-ported onto the restructured kernel (use_kv_rows threaded
  through the split iter functions; the dequant loader takes the rows as indices, so rows +
  native quant compose). #33992's fattn.cu hunk conflicted with master's rewritten kv_rows
  gate: resolved to the validated next48 routing form (NVIDIA VEC/MMA with softcap gate,
  RDNA3 DKQ<=256 -> MMA, else TILE), folding in the old per-arch routing commit. #34389
  commit 2 (prompt-graph capture) DROPPED: HIP compile-time excluded (no-op on this rig) and
  it conflicts with the #34725 header split.
- NOTE 12-13: master's +48 touches none of the fattn files; overlaps were one
  mmvf-signature line in ggml-cuda.cu and COHERE_ASR arch lines in llama-context.cpp. The
  #25592 checkpoint conflict vs upstream #34101 recurred identically - resolved by picking
  the ALREADY-resolved commit aa1db21e6 from inference-next47 instead of re-resolving.
  q8_0 tile reads (other session's work, kept per user): native Q8_0 K/V reads in the RDNA2
  tile kernel (fattn-tile.cu/.cuh + the dkq256-dv256 q8_0-q8_0 instance), skipping the
  q8_0->F16 pre-conversion on the 6800 XT path.
- NOTE 12-10: master's +75 touches none of the 4 fattn files, but adds
  d521ac526 "qwen4exp: attend to the QSA selection through K/V row lists" (#33007): the
  auto_fkvr gate in llama-context.cpp is now kv_unified || (indexer_kpool > 0 &&
  n_seq_max == 1) - kv_rows auto-enables for single-stream QSA models too. Prod is
  kv_unified, so no behavior change there. All 15 picks clean except the #25592
  checkpoint commit: upstream #34101 ("thin out old context checkpoints by the min-step
  spacing") replaced the forward min-step eviction scan that #25592 was built on with a
  backward scan (keep current-task ckpts, the oldest, and the newest of each min-step
  span) plus a supersede-same-n_tokens block. Resolved by keeping BOTH: #25592's
  early-return (an equivalent checkpoint already exists -> skip creation, so a just
  restored checkpoint is not re-saved) before upstream's new scan. Verified coherent:
  5-arg get_reuse + ctx_tgt_state_exact() helper + pos_min=pos_max for FULL/RS rm types.
- NOTE 12-08 (this round): master's +15 touches NONE of the patch-set files - all 15 picks
  applied clean and the 4 fattn files, llama-context.cpp and server-context.cpp are
  byte-identical to the validated next45. The +15 is UI/MCP (#34091), the argmax all-neg-inf
  fix (#33974), CUDA fusion/GDN/inkling2, rpc, server stop-req, ggml-cpu. PR #33774
  (zero-copy KV) is NOT merged upstream and the kvoff experiments from the debug session are
  intentionally not part of this set (dead end).
- NOTE 12-08 (this round): kvrows is BACK because the garbage cause was found and fixed in a
  separate session: the AMD MMA f16 kernel (RDNA3/7900 XT) never gathered K/V through the
  rows list (KV_indirection = use_sparse only) -> cross-sequence KV reads at 2+ concurrent
  sessions -> `///////` from token 0 (the next38/39/42b episodes; the next41 A/B was the
  decisive clean/garble pair). The fix = upstream PR #33992 (pepijndevos, OPEN, cherry-picked
  as 9d597bd3e): threads use_kv_rows through the 3 MMA template functions, AMD
  KV_indirection = use_sparse || use_kv_rows, rows instances compiled for DKQ <= 256 only
  (GGML_ASSERT(!use_kv_rows) elsewhere). The PR's fattn.cu hunk CONFLICTS with the fork's
  routing block (upstream: NVIDIA->MMA, all AMD->NONE; fork: NVIDIA->VEC/MMA, RDNA3->MMA,
  RDNA2->TILE). Resolved by keeping the fork structure + the PR's two gates: AMD->MMA only
  when DKQ <= 256, and MMA (both archs) only when softcap == 0 or head in {128,256,512} (the
  rows+softcap instances only exist for those heads). RDNA3 + DKQ > 256 falls to the TILE
  head-size check like before. #33992's mma hunk applied byte-clean (fork file == PR base).
- NOTE 12-08: master's +73 includes the merged kv_rows PRs (#33427 f16-conv rows, #33608,
  #33887, #34025) - launch_fattn now converts ALL K/V (not just the listed rows) when there
  are several streams (K->ne[3] > 1), which covers the multi-slot f16-conversion side of the
  old bug on the host side. The fork's tile gather + #33992 stay the kernel-side fix.
- NOTE 12-08: ppsync (the #30685 PP graph-reuse synchronize re-add) IS in this build - it
  was the insurance from the next42b round; the #30685 removal is still unfixed upstream.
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

## Cherry-picked PRs (open upstream as of 2026-12-16)

Plus the tile rows gather (re-ported to the #34513/#34725-restructured kernel) + the PP
re-reservation fix + ppsync + prompt-clear cell sync (this branch's own work, not upstream
PRs). NO hipCUB argsort. See the `kvrows-wip` branch for the fix + its debug history.

| PR | what | author | commits here | why |
|---|---|---|---|---|
| #31751 | hip: avoid RDNA3 MMQ spills in the J=32 kernel | ravel7524 | 1 commit | the Q8_0-layout MMQ J=32 kernels fully unroll the inner K loop and spill; keep it rolled. mmq-vec-dot.cuh |
| #31761 | hip: increase KV batch size for D256 tile attention | ravel7524 | 1 commit (CLOSED unmerged, kept: not superseded - master still ships nbatch_K=64 for the D256 columns) | nbatch_K 64->128 for the two-column D256 tile on RDNA + occupancy hint 8->6. fattn-tile.cuh (config table; resolved against the new type-prefixed format) |
| #25592 (rebased) | server: checkpoint handling for hybrid/recurrent + drop unsafe rs rollback | krim | 2 commits (#24055 + drop rs rollback fast-path) | pos_min = pos_max for FULL/RS checkpoints + the ctx_tgt_state_exact() get_reuse semantics + drop the unsafe rollback fast-path |
| #34389 (commit 1 only) | CUDA: keep up to 4 graph executables per chunk | vladimirmoushkov | 1 commit (PR CLOSED unmerged; commit 2 dropped: HIP-excluded no-op + conflicts with the #34725 header split) | the cudaGraphExecUpdate failure path keeps alternation topologies (hybrid first-ubatch state clearing) instead of re-instantiating; GGML_HIP_GRAPHS is ON by default so it applies to the AMD cards. ggml-cuda.cu + graph.cuh |
| #33992 | hip: support kv_rows flash attention on RDNA3/4 | pepijndevos | 1 commit (fattn.cu hunk resolved by hand to the next48 routing form, see NOTE 12-16) | THE kvrows garbage fix: the AMD MMA f16 kernel read K/V densely and paired cell i with the mask of rows[i] -> cross-sequence KV at 2+ concurrent sessions -> `///////`. Threads use_kv_rows through the kernel, AMD KV_indirection = use_sparse \|\| use_kv_rows, rows instances for DKQ <= 256. fattn-mma-f16.cuh + fattn.cu |

Devops: the rig Dockerfiles (ROCm 7.2.4 + ROCm 10.x version arg + MARCH build-arg + BuildKit cache mount + HIP_ARGSORT_CUB arg), restored/kept on this base.

## Excluded PRs

| PR | reason |
|---|---|
| #33161 | MERGED upstream (4a32c88fe, single squash incl. the reviewer suggestion): constant V load length / min->ternary in the FP16 MMA FA. Our 3 picks DROPPED this round - it is in master |
| #31234 | MERGED upstream (fe1563f36): native q4_0/q8_0 K/V tile kernels (RDNA3/4 preference gate). Supersedes the other session's native q8_0 RDNA2 commits - both DROPPED this round; master's dequant loader covers prod's RDNA2 shapes via fall-through with no gate change (see NOTE 12-16) |
| #34597 | MERGED upstream (499cfcc9d): FA mask-scan sequence-stride OOB fix. Supersedes our scan-skip pick - DROPPED this round (the skip worked around exactly that OOB) |
| #31669 | MERGED upstream 2026-11-29 (d35dc4d9e, in master 918fe468d): GDN use replay instead of rollback. Dropped - it is in master (same arch gate, replay on for all three rig models, no config) |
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
4. `git checkout -f -B inference master`, cherry-pick in the table order, then the tile rows
   gather re-port (use_kv_rows through the iter templates + gather gates + normal-path rows
   instantiation) + PR #33992 + PP re-reservation + ppsync + prompt-clear sync. #33992's
   fattn.cu hunk conflicts with master's kv_rows gate: resolve to the fork routing form
   (NVIDIA VEC/MMA + softcap gate, RDNA3 DKQ<=256 -> MMA, else TILE head-size check).
   Restore the devops Dockerfiles from the previous inference devops commit (`git checkout <old-inference-devops> -- .devops/cuda-rocm*.Dockerfile INFERENCE.md`)
5. watch the new master delta for fattn/server file changes: master restructured FA heavily
   (#34725/#34513) and keeps merging FA PRs - re-check which tracked picks it supersedes
   (#33161, #31234 and #34597 were all superseded on 12-16) before picking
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
