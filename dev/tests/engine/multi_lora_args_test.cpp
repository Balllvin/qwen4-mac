// C++ unit tests for Multi-LoRA NativeArguments, ModelDescriptor, and QwenAttentionWeights.

#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "engine/NativeArguments.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace splash;
using namespace splash::engine;
using splash::test::rejects;
using splash::test::require;

class Qwen4ModelDirectory final {
public:
  explicit Qwen4ModelDirectory(const std::filesystem::path &modelConfigs) {
    for (const char *directory : {"target", "draft"})
      std::filesystem::create_directory(path() / directory);
    test::writeFile(path() / "model.json",
                    R"({"version":1,"model":"local/Qwen4-35B-NVFP4",)"
                    R"("target_format":"mlx-affine","vision_format":"none"})");
    const std::filesystem::path configs = modelConfigs / "qwen4-35b-a3b";
    std::filesystem::copy_file(configs / "mlx-config.json", path() / "config.json");
    std::filesystem::copy_file(configs / "draft" / "config.json", path() / "draft" / "config.json");
  }

  [[nodiscard]] const std::filesystem::path &path() const noexcept { return dir_.path(); }

private:
  test::TemporaryDirectory dir_{"splash-multi-lora-model"};
};

std::filesystem::path makeFakeAdapter(const std::filesystem::path &root, const std::string &name,
                                      std::string_view weightBytes, uint32_t rank = 32) {
  const std::filesystem::path folder = root / name;
  std::filesystem::create_directories(folder);
  test::writeFile(folder / "adapter_config.json",
                  "{\"r\":" + std::to_string(rank) + ",\"lora_alpha\":64,\"peft_type\":\"LORA\"}");
  test::writeFile(folder / "adapter_model.safetensors", weightBytes);
  return folder;
}

NativeArguments parseCmd(const std::vector<std::string> &args) {
  std::vector<const char *> argv{"splash"};
  for (const std::string &a : args) argv.push_back(a.c_str());
  return parseNativeArguments(static_cast<int>(argv.size()), argv.data());
}

void testNativeArgumentsAndDescriptor(const std::filesystem::path &modelConfigs) {
  Qwen4ModelDirectory modelDir(modelConfigs);
  test::TemporaryDirectory adaptersDir("splash-multi-lora-adapters");
  const auto bsDir = makeFakeAdapter(adaptersDir.path(), "bscode", "bs-v2.2-weights", 32);
  const auto hermesDir = makeFakeAdapter(adaptersDir.path(), "hermes", "sun-hermes-weights", 32);
  const auto extraDir = makeFakeAdapter(adaptersDir.path(), "extra", "extra-weights", 16);

  const std::vector<std::string> base{"serve-native", modelDir.path().string(), "65536", "17179869184"};

  {
    auto cmd = base;
    cmd.insert(cmd.end(), {"--lora-adapter", bsDir.string()});
    const NativeArguments parsed = parseCmd(cmd);
    require(parsed.model.loraAdapters.size() == 1, "single --lora-adapter loads 1 adapter");
    require(parsed.model.defaultLoraAdapterId == 1, "single --lora-adapter sets default id 1");
    require(!parsed.model.loraAdapters[0].fingerprintSha256.empty(), "adapter fingerprint computed");
  }

  {
    auto cmd = base;
    cmd.insert(cmd.end(), {"--lora-adapters", "bscode=" + bsDir.string() + ",hermes=" + hermesDir.string()});
    const NativeArguments parsed = parseCmd(cmd);
    require(parsed.model.loraAdapters.size() == 2, "two named adapters loaded");
    require(parsed.model.defaultLoraAdapterId == 0, "default adapter is base (0) without --lora-adapter");
    require(parsed.model.loraAdapters[0].name == "bscode", "slot 1 is bscode");
    require(parsed.model.loraAdapters[1].name == "hermes", "slot 2 is hermes");
    require(parsed.model.loraAdapters[0].fingerprintSha256 != parsed.model.loraAdapters[1].fingerprintSha256,
            "distinct weights produce distinct SHA-256 fingerprints");
  }

  {
    auto cmd = base;
    cmd.insert(cmd.end(),
               {"--lora-adapter", bsDir.string(), "--lora-adapters",
                "bscode=" + bsDir.string() + ",hermes=" + hermesDir.string()});
    const NativeArguments parsed = parseCmd(cmd);
    require(parsed.model.loraAdapters.size() == 2, "matching --lora-adapter reuses bscode slot");
    require(parsed.model.defaultLoraAdapterId == 1, "defaultLoraAdapterId points to bscode slot 1");
  }

  {
    auto cmd = base;
    cmd.insert(cmd.end(),
               {"--lora-adapter", extraDir.string(), "--lora-adapters",
                "bscode=" + bsDir.string() + ",hermes=" + hermesDir.string()});
    const NativeArguments parsed = parseCmd(cmd);
    require(parsed.model.loraAdapters.size() == 3, "distinct --lora-adapter appends slot 3");
    require(parsed.model.defaultLoraAdapterId == 3, "defaultLoraAdapterId points to appended slot 3");
  }

  for (const std::string &bad :
       std::vector<std::string>{"", "bscode", "=" + bsDir.string(), "bscode=",
                                "base=" + bsDir.string(), "BASE=" + bsDir.string(),
                                "Base=" + bsDir.string(),
                                "-bad=" + bsDir.string(),
                                "a=" + bsDir.string() + ",a=" + hermesDir.string(),
                                "Smaug=" + bsDir.string() + ",smaug=" + hermesDir.string(),
                                "bscode=" + bsDir.string() + ",BsCode=" + hermesDir.string()}) {
    auto cmd = base;
    cmd.insert(cmd.end(), {"--lora-adapters", bad});
    rejects([&] { static_cast<void>(parseCmd(cmd)); }, "--lora-adapters",
            "invalid --lora-adapters: " + bad);
  }

  {
    auto cmd = base;
    cmd.insert(cmd.end(),
               {"--lora-adapters", "Smaug=" + bsDir.string(), "--lora-adapters",
                "smaug=" + hermesDir.string()});
    rejects([&] { static_cast<void>(parseCmd(cmd)); }, "--lora-adapters",
            "case-colliding --lora-adapters across flags");
  }

  {
    auto cmd = base;
    cmd.insert(cmd.end(),
               {"--lora-adapter", extraDir.string(), "--lora-adapters",
                "Default=" + bsDir.string()});
    const NativeArguments parsed = parseCmd(cmd);
    require(parsed.model.loraAdapters.size() == 2, "Default + distinct --lora-adapter loads 2");
    require(parsed.model.loraAdapters[0].name == "Default", "slot 1 keeps Default");
    require(parsed.model.loraAdapters[1].name == "_default",
            "appended default name avoids case-insensitive collision with Default");
  }

  {
    const model::ModelDescriptor baseDescriptor = model::inspectModelRoot(modelDir.path());
    const std::vector<std::pair<std::string, std::filesystem::path>> colliding{
        {"Smaug", bsDir}, {"smaug", hermesDir}};
    rejects([&] { static_cast<void>(model::withLoraAdapters(baseDescriptor, colliding, std::nullopt)); },
            "duplicate LoRA adapter name",
            "ModelDescriptor::withLoraAdapters rejects case-colliding names");
    const std::vector<std::pair<std::string, std::filesystem::path>> reserved{{"Base", bsDir}};
    rejects([&] { static_cast<void>(model::withLoraAdapters(baseDescriptor, reserved, std::nullopt)); },
            "invalid LoRA adapter name",
            "ModelDescriptor::withLoraAdapters rejects case-insensitive base");
  }
}

void testAttentionLoraTable() {
  model::QwenAttentionWeights attn;
  require(attn.loras.size() == 1, "slot 0 (base) initialized by default");
  require(attn.loraFor(0).maxRank() == 0, "base slot 0 has rank 0 (no LoRA)");
  rejects([&] { static_cast<void>(attn.loraFor(1)); }, "out of range", "out-of-range slot throws");

  attn.loras.resize(3);
  attn.loras[1].q = ops::LoraAdapter{.inputWidth = 2560, .outputWidth = 2048, .rank = 16, .scale = 2.0F};
  attn.loras[2].q = ops::LoraAdapter{.inputWidth = 2560, .outputWidth = 2048, .rank = 32, .scale = 1.5F};
  require(attn.loraFor(0).maxRank() == 0, "slot 0 remains empty");
  require(attn.loraFor(1).maxRank() == 16, "slot 1 holds rank 16");
  require(attn.loraFor(2).maxRank() == 32, "slot 2 holds rank 32");
  require(attn.maxLoraRank() == 32, "maxLoraRank spans all loaded adapters");
  rejects([&] { static_cast<void>(attn.loraFor(3)); }, "out of range", "slot past N throws");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: multi-lora-args-test <model-configs-dir>\n";
    return 2;
  }
  try {
    testNativeArgumentsAndDescriptor(argv[1]);
    testAttentionLoraTable();
  } catch (const std::exception &error) {
    std::cerr << "multi-lora-args-test FAILED: " << error.what() << "\n";
    return 1;
  }
  std::cout << "multi-lora-args-test passed (NativeArguments, ModelDescriptor::withLoraAdapters, QwenAttentionWeights)\n";
  return 0;
}
