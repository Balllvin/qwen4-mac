// Pure-CPU C++ unit tests for Multi-LoRA Engine KV/prefix/SSD cache isolation
// and Scheduler mixed-adapter continuous batching & fairness.

#include "TestMetalMemory.hpp"
#include "EngineHarness.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "engine/Cache.hpp"
#include "engine/Engine.hpp"
#include "engine/KvCache.hpp"
#include "engine/Scheduler.hpp"

#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace splash;
using namespace splash::engine;
using splash::test::rejects;
using splash::test::require;

void testEngineCacheIsolationInMemoryAndPersistent() {
  const CacheSalt baseSalt = deriveAdapterCacheSalt("splash-lora-base-v1", "");
  const CacheSalt bscodeSalt = deriveAdapterCacheSalt("splash-lora-adapter-v1", "aaa111bscode");
  const CacheSalt hermesSalt = deriveAdapterCacheSalt("splash-lora-adapter-v1", "bbb222hermes");
  const CacheSalt hermesV2Salt = deriveAdapterCacheSalt("splash-lora-adapter-v1", "ccc333hermesv2");

  require(baseSalt != bscodeSalt && bscodeSalt != hermesSalt && baseSalt != hermesSalt,
          "adapter cache salts are pairwise distinct");
  require(mixAdapterCacheSalt({0, 0}, bscodeSalt) != mixAdapterCacheSalt({0, 0}, hermesSalt),
          "mixed empty user salt differs per adapter");
  require(mixAdapterCacheSalt({42, 99}, bscodeSalt) != mixAdapterCacheSalt({0, 0}, bscodeSalt),
          "user cache_salt remains isolated within the same adapter");

  EngineConfig cfg;
  cfg.loraAdapterSalts = {baseSalt, bscodeSalt, hermesSalt};
  test::EngineHarness h({.pages = 128, .engine = cfg});

  std::vector<uint32_t> prompt(256);
  for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 100 + (i % 50);

  auto submitAndRun = [&](uint64_t id, uint32_t adapterId, CacheSalt userSalt = {}) -> uint32_t {
    EngineRequest req = test::request(id, prompt);
    req.maxNewTokens = 1;
    req.loraAdapterId = adapterId;
    req.cacheSalt = userSalt;
    h.engine.submit(std::move(req));
    h.runUntil([&] { return h.events.reasons.contains(id); }, "request completes", 2000);
    for (size_t i = 0; i < h.events.startIds.size(); ++i) {
      if (h.events.startIds[i] == id) return h.events.starts[i];
    }
    throw std::runtime_error("missing start event for request " + std::to_string(id));
  };

  {
    EngineRequest bad = test::request(999, prompt);
    bad.maxNewTokens = 1;
    bad.loraAdapterId = 99;
    rejects([&] { h.engine.submit(std::move(bad)); }, "unknown LoRA adapter id",
            "unknown adapter id rejected by Engine::submit");
  }

  require(submitAndRun(1, 1) == 0, "first bscode request is cold");
  const uint32_t bsHit = submitAndRun(2, 1);
  require(bsHit > 0, "second bscode request hits bscode KV/state cache");
  require(submitAndRun(3, 2) == 0, "hermes does NOT collide with bscode KV/state cache");
  require(submitAndRun(4, 0) == 0, "base does NOT collide with bscode or hermes KV/state cache");
  require(submitAndRun(5, 2) == bsHit, "second hermes request hits hermes KV/state cache");
  require(submitAndRun(6, 0) == bsHit, "second base request hits base KV/state cache");
  require(submitAndRun(7, 1, {42, 99}) == 0, "user cache_salt stays isolated inside bscode");

  // Persistent SSD cache isolation across restart (Cache::adopt) + adapter weight update.
  {
    auto stateLabels = std::make_shared<std::vector<std::vector<std::byte>>>();
    struct MinimalState final : CompositeState {
      struct DoneOffload final : StateOffload {
        DoneOffload(uint64_t size, std::shared_ptr<std::vector<std::vector<std::byte>>> labels)
            : result_(std::make_shared<MinimalState>(size, true, std::move(labels))) {}
        [[nodiscard]] bool ready() const noexcept override { return true; }
        [[nodiscard]] bool finish() override { return true; }
        [[nodiscard]] const std::shared_ptr<const CompositeState> &state() const noexcept override { return result_; }
        std::shared_ptr<const CompositeState> result_;
      };
      MinimalState(uint64_t size, bool disk, std::shared_ptr<std::vector<std::vector<std::byte>>> labels)
          : size_(size), disk_(disk), labels_(std::move(labels)) {}
      uint64_t bytes() const noexcept override { return size_; }
      uint64_t residentBytes() const noexcept override { return disk_ ? 0 : size_; }
      bool writable() const noexcept override { return !disk_; }
      bool canOffload() const noexcept override { return !disk_; }
      std::unique_ptr<StateOffload> offload(std::function<void()>) const override {
        return std::make_unique<DoneOffload>(size_, labels_);
      }
      std::unique_ptr<StateOffload> persist(std::function<void()>) const override {
        return std::make_unique<DoneOffload>(size_, labels_);
      }
      void label(std::vector<std::byte> bytes) const override {
        if (labels_) labels_->push_back(std::move(bytes));
      }
      uint64_t size_ = 0;
      bool disk_ = false;
      std::shared_ptr<std::vector<std::vector<std::byte>>> labels_;
    };

    test::TestKvStorage storageA(128, 100, 1, 10);
    storageA.budgetPages = 128;
    KvPool poolA(storageA, 0);
    test::TestKvTier tierA(/*persistent=*/true);
    tierA.capacity = 256;
    tierA.transferLimit = 64;
    Cache cacheA(poolA, &tierA, nullptr);

    auto populateDisk = [&](uint64_t reqId, CacheSalt effectiveSalt) {
      const PromptIdentity pid{{}, effectiveSalt};
      cacheA.beginRequest(reqId);
      require(cacheA.ensureTokens(reqId, static_cast<uint32_t>(prompt.size())).granted(),
              "admit tokens for persistent cache test");
      const uint64_t deepBlock = test::publishBlocks(cacheA, reqId, prompt, 256, pid);
      require(deepBlock != 0, "deep block published");
      cacheA.publishCompositeState(deepBlock, std::make_shared<MinimalState>(128, false, stateLabels), false, reqId);
      cacheA.endRequest(reqId);
      PersistStatus status = PersistStatus::Started;
      for (int i = 0; i < 32 && status != PersistStatus::Durable; ++i) {
        status = cacheA.persist(deepBlock);
        tierA.complete();
        static_cast<void>(cacheA.pollTransfers());
      }
      require(status == PersistStatus::Durable, "persistent KV chain became durable on tier");
    };

    populateDisk(101, mixAdapterCacheSalt({}, baseSalt));
    populateDisk(102, mixAdapterCacheSalt({}, bscodeSalt));
    populateDisk(103, mixAdapterCacheSalt({}, hermesSalt));

    const std::vector<std::vector<std::byte>> kvLabels = tierA.labels();
    require(kvLabels.size() == 24, "8 pages x 3 adapters persisted to disk tier");
    require(stateLabels->size() == 3, "3 restore point states persisted to disk tier");

    test::TestKvStorage storageB(128, 100, 1, 10);
    storageB.budgetPages = 128;
    KvPool poolB(storageB, 0);
    test::TestKvTier tierB(/*persistent=*/true);
    tierB.capacity = 256;
    tierB.transferLimit = 64;
    Cache cacheB(poolB, &tierB, nullptr);

    std::vector<PersistedKv> persistedKv;
    for (const auto &label : kvLabels) {
      persistedKv.push_back(
          {label,
           [&](std::shared_ptr<KvDiskSlot> into) { return tierB.adopt(kv::Component::Base, std::move(into)); },
           kv::Component::Base});
    }
    std::vector<PersistedState> persistedStates;
    for (const auto &label : *stateLabels) {
      persistedStates.push_back(
          {label, [](uint32_t) -> std::shared_ptr<const CompositeState> {
             return std::make_shared<MinimalState>(128, true, nullptr);
           }});
    }
    const CacheAdoption adopted = cacheB.adopt(std::move(persistedKv), std::move(persistedStates));
    require(adopted.blocks == 24 && adopted.states == 3,
            "all 24 persisted KV blocks and 3 states adopted on restart");

    std::vector<uint32_t> followPrompt = prompt;
    followPrompt.push_back(777);
    const auto lookupTokens = [&](CacheSalt salt) {
      const CacheLookup found = cacheB.lookup(followPrompt, PromptIdentity{{}, salt});
      return found.resumeBoundary();
    };
    require(lookupTokens(mixAdapterCacheSalt({}, baseSalt)) == 256, "persisted base prefix hits");
    require(lookupTokens(mixAdapterCacheSalt({}, bscodeSalt)) == 256, "persisted bscode prefix hits");
    require(lookupTokens(mixAdapterCacheSalt({}, hermesSalt)) == 256, "persisted hermes prefix hits");
    require(lookupTokens(mixAdapterCacheSalt({}, hermesV2Salt)) == 0,
            "updated adapter SHA-256 misses stale persistent disk cache");
  }
}

void testSchedulerMixedAdapterBatchingAndFairness() {
  SchedulerConfig cfg;
  cfg.limits.lanes = 4;
  cfg.limits.commandRows = 2048;
  cfg.limits.lanesPastChunk = 1;
  cfg.limits.attentionPairs = 1ULL << 40;
  cfg.limits.maximumPasses = 1;

  struct SimpleWork final : model::PrefillWorkSource {
    [[nodiscard]] model::CommandWork prefillWork(std::span<const model::PrefillLane> lanes,
                                                 uint32_t, uint32_t) const override {
      model::CommandWork w;
      for (const auto &l : lanes) w.layerAttentionPairs += l.rows;
      w.attentionPairs = w.layerAttentionPairs;
      return w;
    }
  } work;

  Scheduler sched(cfg, work);
  sched.submit({.id = 1, .priority = RequestPriority::Normal, .prefillTokens = 64, .loraAdapterId = 1});
  sched.submit({.id = 2, .priority = RequestPriority::Normal, .prefillTokens = 64, .loraAdapterId = 1});
  sched.submit({.id = 3, .priority = RequestPriority::Normal, .prefillTokens = 64, .loraAdapterId = 2});
  sched.submit({.id = 4, .priority = RequestPriority::Normal, .prefillTokens = 64, .loraAdapterId = 2});
  sched.submit({.id = 5, .priority = RequestPriority::Normal, .prefillTokens = 64, .loraAdapterId = 0});
  for (uint64_t id = 1; id <= 5; ++id) sched.resourcesReady(id, 0);

  auto adapterOf = [](uint64_t id) -> uint32_t {
    if (id == 1 || id == 2) return 1;
    if (id == 3 || id == 4) return 2;
    return 0;
  };

  // Drain all 3 prefill buckets (bscode, hermes, base); interleaved decode steps
  // may run once earlier buckets enter Decode, and EVERY batch must stay adapter-homogeneous.
  int prefillBatches = 0;
  double t = 0.0;
  for (int tick = 0; tick < 20 && prefillBatches < 3; ++tick, t += 1.0) {
    const auto plan = sched.next({.now = t});
    require(plan.has_value(), "scheduler produces work");
    const uint32_t expectedAdapter = adapterOf(plan->items.front().requestId);
    for (const auto &item : plan->items) {
      require(adapterOf(item.requestId) == expectedAdapter,
              "batch must NEVER mix LoRA adapters");
    }
    if (plan->kind == WorkKind::Prefill) {
      ++prefillBatches;
      if (expectedAdapter == 1) require(plan->items.size() == 2, "two bscode prefills batch together");
      if (expectedAdapter == 2) require(plan->items.size() == 2, "two hermes prefills batch together");
      if (expectedAdapter == 0) require(plan->items.size() == 1, "base prefill runs alone");
    }
    sched.commit(*plan, {.now = t});
    std::vector<StepResult> results;
    for (const auto &item : plan->items) {
      if (plan->kind == WorkKind::Prefill)
        results.push_back({.requestId = item.requestId, .consumedPromptTokens = item.tokenCount});
      else
        results.push_back({.requestId = item.requestId, .committedTokens = 1});
    }
    sched.complete(*plan, results, {.wallMilliseconds = 1.0}, t + 0.5);
  }
  require(prefillBatches == 3, "all 3 adapter prefill buckets completed");

  {
    BatchPlan mixed;
    mixed.kind = WorkKind::Decode;
    mixed.decodeStage = DecodeStage::Regular;
    mixed.items = {{1, 0, 0}, {3, 0, 0}};
    rejects([&] { sched.commit(mixed, {.now = 10.0}); }, "scheduler state",
            "Scheduler::commit rejects mixed-adapter batch");
  }

  std::map<uint32_t, int> decodeCounts;
  for (int step = 0; step < 6; ++step) {
    const auto plan = sched.next({.now = 20.0 + step});
    require(plan.has_value() && plan->kind == WorkKind::Decode, "decode plan produced");
    const uint32_t expectedAdapter = adapterOf(plan->items.front().requestId);
    for (const auto &item : plan->items) {
      require(adapterOf(item.requestId) == expectedAdapter,
              "decode batch must NEVER mix LoRA adapters");
    }
    if (expectedAdapter == 1) require(plan->items.size() == 2, "two bscode decoders batch together");
    if (expectedAdapter == 2) require(plan->items.size() == 2, "two hermes decoders batch together");
    if (expectedAdapter == 0) require(plan->items.size() == 1, "base decoder runs cleanly");
    ++decodeCounts[expectedAdapter];

    sched.commit(*plan, {.now = 20.0 + step});
    std::vector<StepResult> results;
    for (const auto &item : plan->items)
      results.push_back({.requestId = item.requestId, .committedTokens = 1});
    sched.complete(*plan, results, {.wallMilliseconds = 1.0}, 20.5 + step);
  }
  require(decodeCounts[0] == 2 && decodeCounts[1] == 2 && decodeCounts[2] == 2,
          "decode round-robins fairly across all 3 adapter buckets (2 batches each)");
}

} // namespace

int main() {
  try {
    testEngineCacheIsolationInMemoryAndPersistent();
    testSchedulerMixedAdapterBatchingAndFairness();
  } catch (const std::exception &error) {
    std::cerr << "multi-lora-engine-test FAILED: " << error.what() << "\n";
    return 1;
  }
  std::cout << "multi-lora-engine-test passed (in-memory & persistent SSD cache isolation, "
               "adapter SHA-256 invalidation, mixed-adapter Scheduler batching & round-robin)\n";
  return 0;
}
