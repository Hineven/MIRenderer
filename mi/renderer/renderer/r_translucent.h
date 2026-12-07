/*
 * Created: 2026/12/07
 * Author:  hineven
 * See LICENSE for licensing.
 */
#ifndef MI_R_TRANSLUCENT_H
#define MI_R_TRANSLUCENT_H

#include <array>
#include <rdg/rdg.h>
#include <rhi/rhi_buffer.h>
#include "../shaders/shared/SharedTranslucent.hlsl"

MI_NAMESPACE_BEGIN

// Renderer-owned translucent state. The RDG handles are rebuilt every frame;
// capacity feedback uses the same three-slot, n-2 readback cadence as HiZ and
// relies on the application's existing frame-end synchronization.
struct TranslucentViewData : public RefCounted<> {
    static constexpr uint32_t kInitialPrimitiveCapacity = 16 * 1024;
    static constexpr uint32_t kMaximumPrimitiveCapacity = 1024 * 1024;
    static constexpr uint32_t kCapacityGranularity = 4096;
    static constexpr uint32_t kShrinkDelayFrames = 120;

    struct ReadbackSlot {
        TRef<RHIBuffer> buffer;
        uint64_t frame_index = UINT64_MAX;
    };

    uint32_t primitive_capacity = kInitialPrimitiveCapacity;
    uint32_t low_usage_frame_count = 0;
    TranslucentPrimitiveReadback last_readback {};
    uint64_t last_readback_frame = UINT64_MAX;
    uint64_t last_overflow_log_frame = UINT64_MAX;
    std::array<ReadbackSlot, 3> readback_slots {};

    TRef<RDGBuffer> primitives;
    TRef<RDGBuffer> keys_a;
    TRef<RDGBuffer> keys_b;
    TRef<RDGBuffer> keys_c;
    TRef<RDGBuffer> values_a;
    TRef<RDGBuffer> values_b;
    TRef<RDGBuffer> requested_count;
    TRef<RDGBuffer> draw_count;
    TRef<RDGBuffer> readback;
    TRef<RDGBuffer> draw_command;

    void BeginFrame(uint64_t frame_index);
    TRef<RHIBuffer> PrepareReadback(uint64_t frame_index);

private:
    void ResolveReadback(uint64_t frame_index);
};

MI_NAMESPACE_END

#endif // MI_R_TRANSLUCENT_H
