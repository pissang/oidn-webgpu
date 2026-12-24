/* Real-GPU ABI consumer for both Viewport C APIs and their C++17 wrappers. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "oidn_webgpu_metal.hpp"
#include "oidn_webgpu_viewport.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static void check(const oidnw::gpu::status &status) {
  oidnw::gpu::require(status.code, status.message.data());
}

static void run(const char *path, bool temporal) {
  constexpr size_t w = 9, h = 7, offset = 256;
  const size_t n = temporal ? 7 : 3;
  const size_t out_w = temporal ? 19 : w, out_h = temporal ? 15 : h;
  const size_t count = out_w * out_h * 3;
  NSData *weights = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
  if (!weights) throw std::runtime_error("could not read model");
  const auto bytes = static_cast<const uint8_t *>(weights.bytes);
  oidnw_viewport_desc desc;
  oidnw_viewport_desc_default(&desc);
  desc.input_width = w;
  desc.input_height = h;
  desc.output_width = out_w;
  desc.output_height = out_h;

  oidnw_device *cpu_device = nullptr;
  std::array<char, 1024> message{};
  oidnw::gpu::require(oidnw_device_create(OIDNW_BACKEND_METAL, &cpu_device, message.data(), message.size()),
    message.data());
  std::unique_ptr<oidnw_device, decltype(&oidnw_device_destroy)> cpu_owner(cpu_device, oidnw_device_destroy);
  oidnw::viewport cpu(cpu_device, bytes, weights.length, desc);

  id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
  if (!metal) throw std::runtime_error("Metal unavailable");
  oidnw_gpu_metal_device_desc metal_settings;
  oidnw_gpu_metal_device_desc_default(&metal_settings);
  metal_settings.device = (__bridge void *)metal;
  auto gpu = oidnw::metal::import_device(metal_settings);
  auto model = oidnw::gpu::load_viewport_model(bytes, weights.length);
  auto device_limits = gpu.limits();
  if (offset % device_limits.image_offset_alignment) throw std::runtime_error("offset alignment");
  id<MTLSharedEvent> ready = [metal newSharedEvent], done = [metal newSharedEvent];
  auto ready_sync = oidnw::metal::import_sync(gpu, (__bridge void *)ready);
  auto done_sync = oidnw::metal::import_sync(gpu, (__bridge void *)done);

  std::array<std::vector<float>, 7> input_values;
  std::array<oidnw_viewport_input, 7> host_images{};
  std::array<oidnw::gpu::buffer, 7> gpu_inputs;
  std::array<id<MTLBuffer>, 7> input_buffers;
  oidnw_gpu_viewport_images images{};
  for (size_t role = 0; role < n; ++role) {
    const auto channels = temporal && (role == 4 || role == 5) ? 1 : 3;
    auto &values = input_values[role];
    values.resize(w * h * channels);
    for (size_t i = 0; i < values.size(); ++i) {
      if (role == 0) values[i] = 0.2f + 1.4f * float(i * 7 % 19) / 18.f;
      else if (role == 1) values[i] = .3f;
      else if (!temporal || role == 3) values[i] = i % 3 == 2 ? 1.f : 0.f;
      else if (role == 2) values[i] = .07f;
      else if (role == 4) values[i] = .2f;
      else if (role == 5) values[i] = 2.f;
      else values[i] = i % 3 == 0 ? 1.f : 0.f;
    }
    const size_t len = values.size() * sizeof(float);
    host_images[role] = {values.data(), len};
    input_buffers[role] = [metal newBufferWithLength:offset + len options:MTLResourceStorageModeShared];
    std::memcpy(static_cast<char *>(input_buffers[role].contents) + offset, values.data(), len);
    gpu_inputs[role] = oidnw::metal::import_buffer(gpu, (__bridge void *)input_buffers[role], offset + len);
    images.inputs[role] = {gpu_inputs[role].get(), offset};
  }

  id<MTLBuffer> outputs[2];
  std::array<oidnw::gpu::buffer, 2> gpu_outputs;
  for (size_t i = 0; i < 2; ++i) {
    const size_t bytes = offset + count * sizeof(float);
    outputs[i] = [metal newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    gpu_outputs[i] = oidnw::metal::import_buffer(gpu, (__bridge void *)outputs[i], bytes);
  }

  images.output = {gpu_outputs[0].get(), offset};
  auto workspace = oidnw::gpu::viewport_workspace::prepare(gpu, model, desc, images);
  std::vector<float> first(count), expected(count);
  oidnw_viewport_output host_output{expected.data(), expected.size() * sizeof(float)};
  for (size_t i = 0; i < 3; ++i) {
    if (i == 2) {
      cpu.reset();
      workspace.reset();
    }
    images.output = {gpu_outputs[i % 2].get(), offset};
    workspace.rebind(images);
    oidnw_viewport_params params;
    oidnw_viewport_params_default(&params);
    if (i % 2 == 0) { params.jitter[0] = -.25f; params.jitter[1] = .25f; }
    cpu.execute(host_images.data(), n, host_output, &params);

    oidnw_gpu_timeline_point wait{ready_sync.get(), i + 1}, signal{done_sync.get(), i + 1};
    oidnw_gpu_viewport_submit_desc submission{nullptr, &params, &wait, 1, &signal, 1};
    auto result = workspace.submit(submission);
    check(result);
    ready.signaledValue = i + 1;
    const auto complete = gpu.wait(result.sequence, 60000000000ull);
    check(complete);
    if (!complete.completed || done.signaledValue < i + 1) throw std::runtime_error("Viewport GPU timeline did not complete");
    const auto *actual = static_cast<const char *>(outputs[i % 2].contents) + offset;
    if (std::memcmp(actual, expected.data(), host_output.bytes) != 0)
      throw std::runtime_error("Viewport CPU and GPU API outputs differ");
    for (float value : expected)
      if (!std::isfinite(value) || value < 0.f) throw std::runtime_error("invalid Viewport output");
    if (i == 0) first = expected;
    else if ((expected == first) != (i == 2 || !temporal)) throw std::runtime_error("unexpected Viewport history");
  }
  std::printf("%s %zu × %zu: host-memory C and imported-buffer C++ frames agree\n",
    temporal ? "Temporal" : "Spatial", out_w, out_h);
}

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 3) throw std::runtime_error("usage: viewport_metal SPATIAL.tza TEMPORAL.tza");
      run(argv[1], false);
      run(argv[2], true);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
}
