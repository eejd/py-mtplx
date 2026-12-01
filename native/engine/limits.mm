// MLX's two command-buffer limits, read and set while the process runs.
//
// MLX closes its open command buffer when the buffer holds more than max_ops
// operations, or when the arrays it has bound add up to more than max_mb
// (counted in units of 2^20 elements).  MLX reads both numbers through its
// runtime configuration (mlx::core::config, the MLX_MAX_OPS_PER_BUFFER and
// MLX_MAX_MB_PER_BUFFER settings) every time the encoder checks them, and the
// device only holds the defaults of the machine it runs on.
//
// A decode step that runs on MLX's graph binds whole weight tensors of
// gigabytes, so the size rule closes a buffer after nearly every launch (plain
// decode on Flash-Next: 389 command buffers a token for 828 launches).  A
// prefill needs the rule: it is what bounds the temporaries one buffer can pin.
// So the size limit has to differ between two phases of one process, and the
// configuration API is the supported way to change it.
#include <mutex>

#include "mlx/backend/metal/device.h"
#include "mlx/config.h"

#include "engine.h"

namespace mtplx_engine {

namespace {

std::mutex g_mutex;

}  // namespace

bool command_buffer_limits(int* ops, int* mb, int set_ops, int set_mb) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto& device = mlx::core::metal::device(mlx::core::Device::gpu);
  const auto [default_ops, default_mb] = device.get_default_max_ops_mb_per_buffer();
  // The effective values (an update or the environment, else the device's
  // defaults) are what the caller gets back, before any change is applied.
  *ops = mlx::core::config::get("MLX_MAX_OPS_PER_BUFFER", default_ops);
  *mb = mlx::core::config::get("MLX_MAX_MB_PER_BUFFER", default_mb);
  if (set_ops > 0) {
    mlx::core::config::update("MLX_MAX_OPS_PER_BUFFER", set_ops);
  }
  if (set_mb > 0) {
    mlx::core::config::update("MLX_MAX_MB_PER_BUFFER", set_mb);
  }
  return true;
}

}  // namespace mtplx_engine
