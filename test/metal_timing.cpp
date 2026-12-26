// Optional bench probe. Observe an existing MLX command buffer, without
// submitting work, waiting on a fence or installing a completion handler.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <mlx/backend/metal/device.h>
#include <mlx/stream.h>

extern "C" MTL::CommandBuffer* sample_buffer() {
    using namespace mlx::core;
    auto stream = peek_default_stream(Device::gpu);
    if (!stream) return nullptr;
    auto buffer = metal::get_command_encoder(*stream).get_command_buffer();
    return buffer ? buffer->retain() : nullptr;
}

extern "C" void read_buffer(MTL::CommandBuffer* buffer, double* times) {
    times[0] = buffer->GPUStartTime();
    times[1] = buffer->GPUEndTime();
    buffer->release();
}
