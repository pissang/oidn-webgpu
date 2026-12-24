#ifndef OIDN_WEBGPU_VIEWPORT_HPP
#define OIDN_WEBGPU_VIEWPORT_HPP
#include "oidn_webgpu_gpu.hpp"
#include <array>
#include <memory>
#include <stdexcept>

namespace oidnw {
class viewport {
  std::unique_ptr<oidnw_viewport, decltype(&oidnw_viewport_destroy)> handle_{nullptr, oidnw_viewport_destroy};

  static void require(int32_t status, const char *message) {
    if (status != OIDNW_OK) throw std::runtime_error(message);
  }

public:
  viewport(const oidnw_device *device, const uint8_t *weights, size_t bytes,
           const oidnw_viewport_desc &description) {
    if (!OIDNW_API_VERSION_IS_COMPATIBLE(oidnw_api_version())) {
      throw std::runtime_error("header/library version mismatch");
    }
    std::array<char, 1024> message{};
    oidnw_viewport *handle = nullptr;
    require(oidnw_viewport_create(device, weights, bytes, &description, &handle,
      message.data(), message.size()), message.data());
    handle_.reset(handle);
  }

  void execute(const oidnw_viewport_input *inputs, size_t count, const oidnw_viewport_output &output,
               const oidnw_viewport_params *params = nullptr) {
    std::array<char, 1024> message{};
    require(oidnw_viewport_execute(handle_.get(), inputs, count, &output, params,
      message.data(), message.size()), message.data());
  }

  void reset() {
    std::array<char, 1024> message{};
    require(oidnw_viewport_reset(handle_.get(), message.data(), message.size()), message.data());
  }
};
}
namespace oidnw::gpu {
using viewport_model = detail::owned<oidnw_gpu_viewport_model, oidnw_gpu_viewport_model_destroy>;

inline viewport_model load_viewport_model(const uint8_t *weights, size_t bytes) {
  require_version();
  oidnw_gpu_viewport_model *handle = nullptr;
  std::array<char, 1024> message{};
  require(oidnw_gpu_viewport_model_create(weights, bytes, &handle, message.data(), message.size()), message.data());
  return viewport_model(handle, {});
}

class viewport_workspace : public detail::owned<oidnw_gpu_viewport, oidnw_gpu_viewport_destroy> {
  using base = detail::owned<oidnw_gpu_viewport, oidnw_gpu_viewport_destroy>;
public:
  using base::base;

  static viewport_workspace prepare(const device &gpu, const viewport_model &model,
      const oidnw_viewport_desc &desc, const oidnw_gpu_viewport_images &images) {
    oidnw_gpu_viewport *handle = nullptr;
    std::array<char, 1024> message{};
    require(oidnw_gpu_viewport_prepare(gpu.get(), model.get(), &desc, &images, &handle,
      message.data(), message.size()), message.data());
    return viewport_workspace(handle, gpu.owner());
  }

  void rebind(const oidnw_gpu_viewport_images &images) {
    std::array<char, 1024> message{};
    require(oidnw_gpu_viewport_rebind(get(), &images, message.data(), message.size()), message.data());
  }

  [[nodiscard]] submission submit(const oidnw_gpu_viewport_submit_desc &desc) {
    submission result;
    result.code = oidnw_gpu_viewport_submit(get(), &desc, &result.sequence, result.message.data(), result.message.size());
    if (result.accepted() && owner()) owner()->record(result.sequence);
    return result;
  }

  void reset() {
    std::array<char, 1024> message{};
    require(oidnw_gpu_viewport_reset(get(), message.data(), message.size()), message.data());
  }
};
}
#endif
