# Serving concurrent coding agents

Build with `make all` on the Mac. The offline profile expects a local NVFP4 bundle including `dflash2` and `adapters/peft`. From the checkout, with the port free, run

```sh
MODEL_DIR="$HOME/models/qwen4/Qwen4-35B-NVFP4" scripts/serve-agents.sh
```

This starts the local model on loopback port 8097. Override `PORT`, `LANES`, `MAX_MEMORY`, `PLE_MEMORY` (bytes), `CACHE_DIR`, `CACHE_DISK` and `HISTORY_SPACING` as needed. The default SSD cache lives under `~/.bs/kv-cache-splash`. Choose a separate directory if another application cleans this path. A build or model change can invalidate restore points. Check `/status` before sending traffic.

## Why concurrency can collapse

A configured slot is a ceiling. A new lane needs recurrent state and KV room. Under a macOS memory warning, starting the next lane can require an allocation that the governor refuses even when the page estimate is above its margin. Existing work can continue. Repeated one-lane batches and a growing queue during overlapping requests are characteristic symptoms.

The governor now requests up to 512 MiB of relief per settled pass when the system warns and a host-refused allocation is waiting, even if the estimated deficit is zero. A larger measured shortfall still uses the existing margin rule. It credits transfers already landing, uses the existing reclaim order, and leaves admission checks in place. A warning alone with no shortfall and no refused work requests no relief.

On hosts without the Xcode Metal tools the build now bundles the optional host-step kernel as source, like the other kernels. The backend compiles it at runtime, checks GPU visibility of the CPU signal and retains its ordinary fallback if compilation or validation fails.

## Reproduce

Run on an idle server. Each line of output summarizes one synchronized burst. The first command reuses lane numbers as width increases and changes a revision near the end of the prompt. The second shares a long system message. Use a new salt per independent sweep to avoid carrying cache entries over between runs.

```sh
python3 dev/benchmarks/serving/agent_burst.py --salt run-1
python3 dev/benchmarks/serving/agent_burst.py --salt run-2 --tag review \
  --shared-lines 8000 --lines 18 --lanes 8 10 12 16 20 --rounds 2
```

The client uses streaming Chat Completions with temperature zero and a 192-token output limit. TTFT includes the first reasoning or content delta. Throughput counts actual generated tokens across clients divided by time from the first send to the last completion. P95 is nearest rank within a burst, so it is the slowest request for fewer than 20 clients. The queue statistic comes from the server. Discard runs with other traffic or restarts. Compare the same cached and input token counts. For a busy machine use `--priority background` and expect foreground work to delay the test.

## Measurements

On one shared 64 GiB M5 Pro, NVFP4 weights and KV, exact FP32 states, BF16 activations, LoRA and DFlash2, the original ten-lane process was under a system warning. Each decode batch in the initial sweep had width one. With the smaller engine and PLE budgets, pressure was normal and the scheduler batched concurrent clients. These are operational before/after results. A restart, other applications, cache residency and automatic verification row selection can all affect timing. The budget change alone recovered batching on the original executable. The measurements do not isolate a speedup from the Metal or governor changes.

The first sweep used 854 tokens per client. The table gives the range of two bursts per width with matching cache-token counts across configurations. At ten clients, 6,656 of 8,540 prompt tokens were cached. The first revision at each new width reuses some earlier lanes, so compare across columns within a row.

| Clients | Original 48 GiB engine, 2 GiB PLE, 10 lanes, output tok/s | 32 GiB engine, 512 MiB PLE, 16 lanes, output tok/s | Original median TTFT (ms) | Tuned median TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 113–115 | 117–124 | 364 | 327–348 |
| 4 | 121–131 | 198–199 | 2,213–2,400 | 690–782 |
| 8 | 134–154 | 281–282 | 4,181–4,820 | 398–625 |
| 10 | 138–149 | 380–397 | 5,704–6,029 | 186–205 |

To isolate the lane choice under normal pressure, both configurations below used the rebuilt server and the smaller budgets. Warm requests shared a 40K-token system prefix. At 16 clients both runs reused 642,048 of 642,492 tokens. Run a priming sweep before comparing warm results.

| Clients | 10 lanes, output tok/s | 16 lanes, output tok/s | 10 lanes, p95 TTFT (ms) | 16 lanes, p95 TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 389–394 | 359–419 | 228–261 | 251–564 |
| 10 | 435–450 | 413–417 | 262–287 | 290–428 |
| 12 | 385–398 | 449–452 | 3,785–4,081 | 345–470 |
| 16 | 401–409 | 488–493 | 4,644–4,865 | 404–601 |
| 20 | 419–429 | 452–454 | 4,799–4,967 | 5,571–5,682 |

The profile defaults to 16 lanes for bursts up to 16. Use `LANES=10` if most bursts are smaller. At 20 clients, some requests still wait for a second wave and p95 increased. The first cold 40K shared prefix took 16.8 s to first token with ten clients on ten lanes. Expect independently cold contexts to cost more prefill time. A 262,144-token per-request limit is not a guarantee that all lanes can simultaneously hold distinct contexts of that size.

Track `memory_governor.system_pressure`, `admission.waiting_memory`, `state.in_use_evictions` and `disk.written_last_day_bytes` in `/status`. Check the width distribution in `/metrics` during overlapping requests. Reducing the engine budget leaves less room for resident history and can increase SSD writes. If disk churn is high, try `HISTORY_SPACING=8192` and measure replay on edited turns before keeping the change.
