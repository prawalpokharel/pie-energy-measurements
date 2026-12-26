# Results

Pie commit `050ad95`, NVIDIA driver 610.57.04, November 13 and 14, 2026.

## Summary

1. **Speculation saves energy when drafts are accepted.** On copy prompts, with
   96 to 98% of drafts accepted, it used 0.22 to 0.74 times the energy
   above idle of run-ahead greedy decoding, across both GPUs.
2. **On story prompts it did not help.** On the L4 it used 1.48 to 1.91 times the
   energy above idle of run-ahead greedy, but most of that is there without any drafting:
   the same example with drafting off already used 1.47 to 1.69 times. On the
   H100 it used 1.04 to 1.13 times the total energy, and 0.99 to 1.04 times the
   energy above idle.
3. **Forking a 1,000-token prefix saved about half the energy at 16 requests
   with Qwen3.5-0.8B on the L4**, against an arm that prefills the prefix again
   for every leaf.
4. **The H100 fork result is not evidence that forking saves energy there.** Between
   about half and all of the 4 to 8% saving with Qwen3-8B can be explained by extra forward
   passes in the arm it was compared with (see "Forking" below).
5. **An idle Pie server holds the GPU at a high clock**, at 1.7 to 2.3 times the
   idle power of a container with no server. There was no control with a plain CUDA
   process, so this may be normal CUDA behaviour and not specific to Pie.
6. **Mean power differed between arms on the H100** (370 to 512 W), so energy
   there is not time multiplied by a constant. On the L4 every arm averaged 69
   to 72 W.

## Method

- Energy is the difference in NVML's cumulative counter
  (`nvmlDeviceGetTotalEnergyConsumption`) over a window. Power, SM clock and
  temperature were also sampled twice a second.
- Each cell is one arm at 1 or 16 concurrent requests. It measures 60 s of
  server idle, then runs whole batches until at least 60 s have passed. A batch
  waits for its slowest request.
- Energy above idle is the load energy minus idle power times load time, using
  the idle window just before that load.
- Cells ran in three rounds, with the order reversed in the second round.
- **Forking:** each request builds a tree with one root, two branches and four
  leaves, then decodes 32 tokens per leaf, one leaf after another. The fork arm
  runs 7 prefill passes (1 root, 2 branches, 4 leaves). The no-fork arm runs 12,
  because it submits root, branch and leaf as three separate passes for each of
  the four leaves.
- **Speculation:** Pie's `cacheback-speculative-decoding` example with up to 4
  drafted tokens ("draft 4") and with drafting off ("draft 0"), against
  `text-completion-bench` at temperature 0 ("run-ahead greedy"). Each request
  decodes 120 tokens. The copy prompts ask for a passage to be repeated, and the
  story prompts ask for a short story.

## Energy ratios

First arm against second, as ratios of mean energy. Below 1 means the first arm
used less. Each entry is **above idle**, with total energy in brackets.

| Test | L4, 0.8B, 1 request | L4, 0.8B, 16 requests | H100, 8B, 1 request | H100, 8B, 16 requests |
|---|---|---|---|---|
| Fork vs no fork, root of about 180 tokens | 0.95 (0.93) | 0.66 (0.66) | 0.96 (0.96) | 0.93 (0.94) |
| Fork vs no fork, about 1,000 tokens | 0.88 (0.87) | 0.51 (0.51) | 0.96 (0.96) | 0.92 (0.93) |
| Fork vs no fork, about 3,000 tokens | not run | not run | 0.96 (0.95) | 0.94 (0.94) |
| Draft 4 vs run-ahead greedy, copy | 0.43 (0.45) | 0.74 (0.74) | 0.22 (0.24) | 0.36 (0.36) |
| Draft 4 vs run-ahead greedy, story | 1.48 (1.51) | 1.91 (1.93) | 0.99 (1.04) | 1.04 (1.13) |
| Draft 0 vs run-ahead greedy, copy | 1.47 (1.49) | 1.60 (1.63) | 0.98 (1.03) | 0.99 (1.08) |
| Draft 0 vs run-ahead greedy, story | 1.47 (1.51) | 1.69 (1.73) | 1.00 (1.04) | 0.98 (1.08) |
| Draft 4 vs draft 0, copy | 0.29 (0.30) | 0.46 (0.45) | 0.23 (0.24) | 0.37 (0.33) |
| Draft 4 vs draft 0, story | 1.01 (1.00) | 1.13 (1.11) | 0.99 (1.00) | 1.06 (1.05) |

Mean acceptance was 96 to 98% on copy prompts and 3 to 6% on story prompts. It
averages per-request rates, and a request that drafted nothing counts as 0%. The
number of drafted tokens was not saved.

For energy above idle, the standard deviation between rounds was at most 3.3% of
the mean on the L4 and 2.7% on the H100. The L4 short-root ratio at 1 request is
the noisiest: 0.98, 0.94 and 0.94 in the three rounds.

## Forking

The two arms differ in two ways: how many prompt tokens they submit, and how
many passes they run. The five extra passes in the no-fork arm explain much of
the result in some cells. Two rough estimates of their share of the saving above
idle:

- **By decoding step:** five times the fork arm's energy per output token. At 16
  requests this is probably too low, because a prefill pass costs more than one
  request's share of a batched decoding step.
- **By fit:** the part of the saving that does not grow with the avoided prompt
  tokens, from a straight line through the root lengths. On the L4 the line has
  only two points, so it cannot be checked.

| | Saving per request, by root length | By decoding step | By fit |
|---|---|---|---|
| H100, 1 request | 13.1, 13.0, 15.2 J | 93, 95, 83% | 96, 97, 83% |
| H100, 16 requests | 1.7, 2.0, 2.1 J | 52, 47, 59% | 104, 87, 82% |
| L4, 1 request | 1.7, 4.7 J | 76, 29% | 61, 22% |
| L4, 16 requests | 1.9, 4.8 J | 8, 4% | 67, 27% |

- On the H100, the saving barely changes while the avoided prompt tokens grow
  from 560 to 8,920. Avoided prefill would not look like that.
- A likely reason is Pie's own page cache. With the 3,000-token root and 16
  requests, the no-fork arm submitted 136,000 prompt tokens per second. Qwen3-8B
  needs roughly 16 GFLOP per token, so an H100 at its peak of about 989 TFLOPS
  (bfloat16) could compute about 60,000. Most of those tokens cannot have been
  recomputed. Pie keeps sealed KV pages by content hash and by default turns this
  off for models with recurrent state, such as Qwen3.5
  (`crates/runtime/src/store/registry.rs`, `store/kv.rs`).
- A client that sends each full prompt in one pass would run 4 prefill passes.
  That baseline was not measured. It would probably do better than the no-fork arm here,
  so these ratios should not be read as fork against an ordinary client.

Two runs would settle this: a one-pass no-fork arm, and the same cells with the
page cache off (`PIE_KV_SHARE=0`).

## Idle power

Every dedicated idle reading, including the short check runs:

| Run | No server | Idle server | SM clock with server |
|---|---|---|---|
| L4, smoke test | not measured | 32.2 W (60 s) | 2,040 MHz |
| L4, check run | 12.3 W (15 s) | 28.5 W (20 s) | 2,040 MHz |
| L4, full run | 18.5 W (60 s) | 37.0 W (300 s) | 2,040 MHz |
| H100, check run | 71.7 W (15 s) | 133.7 W (20 s) | 1,980 MHz |
| H100, instance A | 69.5 W (60 s) | 117.0 W (300 s) | 1,980 MHz |
| H100, instance B | 69.3 W (60 s) | 116.2 W (300 s) | 1,980 MHz |
| H100, instance C | 67.7 W (60 s) | 115.2 W (300 s) | 1,980 MHz |

The idle windows before each cell read 34.8 to 37.8 W in the L4 full run, 114.9 to
125.6 W on H100 instances A to C, and 131.7 to 133.8 W in the H100 check run.

"No server" means no process was using CUDA. The GPU was also warmer with the
server up (77 °C against 56 °C in the L4 full run), which adds some power.

## Are the outputs the same?

All arms pick the most likely token at each step, so they are meant to agree.
They often did not. The checks compared 16 prompts, one request at a time:

| Same 120 tokens | L4 | H100, instance A |
|---|---|---|
| Copy: run-ahead greedy and draft 0 | 14 of 16 | 16 of 16 |
| Copy: draft 0 and draft 4 | 11 of 16 | 16 of 16 |
| Story: run-ahead greedy and draft 0 | 0 of 16 | 15 of 16 |
| Story: draft 0 and draft 4 | 2 of 16 | 6 of 16 |

The cause was not tested. Near-ties in bfloat16 are one explanation. The
speculation example's own documentation says draft 0 and draft 4 must give
identical tokens, so this is worth a closer look.

Repeating a request on its own gave the same tokens in every L4 speculation check. At
16 concurrent requests that did not always hold: in the L4 no-fork arm with the
1,000-token root, only 3 and 4 of 16 first-batch requests matched between rounds. On the H100, one
story prompt gave a different result on its second run-ahead call, on all three
instances. The first call may have computed the prompt and the second reused
cached pages, but that was not tested either.

## Limits

- One Pie commit and one model per GPU type, so GPU and model effects cannot be
  separated.
- The H100 results combine two instances. A stopped after 32 cells. The rest ran
  on B, which was preempted, and again on C. The tables use A and C. For the 21
  arms measured on both, energy above idle differed by 1.0% on average and 4.7%
  at most. B is a replica of C: 36 cells differed by 0.8% on average and 1.9% at
  most above idle, and by 1.4% and 3.9% in total energy. No GPU UUIDs were
  recorded, so the instances may not be different physical GPUs.
- Three H100 cells were never run: the third round of story prompts at 16
  requests. In the second round, the 16-request copy comparison against
  run-ahead greedy uses two different instances.
- The same 16 prompts repeat within and across cells. With Qwen3-8B, both arms
  therefore also reused pages from earlier requests, so there is no cold-cache
  result.
- L4 loads ran at 81 to 83 °C, and the SM clock dropped as low as 855 MHz.
  Throttle reasons were not recorded, so heat may have limited it as well as the
  72 W power cap.
- The size of the fork saving depends on the choice of 32 output tokens per leaf.
- The counter covers the whole GPU, and only the GPU. CPU and memory energy are
  not included.
