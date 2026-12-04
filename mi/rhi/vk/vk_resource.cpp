/*
 * Created: 2024/7/8
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "vk_resource.h"

#include <ranges>

#include "vk_as.h"
#include "vk_conversion.h"

MI_NAMESPACE_BEGIN

VulkanSampler::VulkanSampler(RHISamplerDesc desc) :
RHISampler(desc) {
    auto device = GetVulkanRHI()->GetDevice();
    auto vk_border_color = vk::BorderColor::eFloatOpaqueBlack;
    if (desc.border_color[0] == 0.0f && desc.border_color[1] == 0.0f &&
        desc.border_color[2] == 0.0f) {
        if (desc.border_color[3] == 0.0f)
            vk_border_color = vk::BorderColor::eFloatTransparentBlack;
        else if (desc.border_color[3] == 1.0f)
            vk_border_color = vk::BorderColor::eFloatOpaqueBlack;
        else
            vk_border_color = vk::BorderColor::eFloatCustomEXT;
    } else if (desc.border_color[0] == 1.0f && desc.border_color[1] == 1.0f &&
               desc.border_color[2] == 1.0f) {
        if (desc.border_color[3] == 1.0f)
            vk_border_color = vk::BorderColor::eFloatOpaqueWhite;
        else
            vk_border_color = vk::BorderColor::eFloatCustomEXT;
    }
    if (vk_border_color == vk::BorderColor::eFloatCustomEXT) {
        mi_check(false, "Not supported yet");
    }
    vk_sampler_ = device.createSampler(
        vk::SamplerCreateInfo()
            .setMagFilter(GetVulkanFilter(desc.mag_filter))
            .setMinFilter(GetVulkanFilter(desc.min_filter))
        .setAddressModeU(GetVulkanAddressingMode(desc.address_mode_u))
        .setAddressModeV(GetVulkanAddressingMode(desc.address_mode_v))
        .setAddressModeW(GetVulkanAddressingMode(desc.address_mode_w))
        .setAnisotropyEnable(VK_FALSE)
        .setMaxAnisotropy(1)
        .setBorderColor(vk_border_color)
        .setUnnormalizedCoordinates(VK_FALSE)
        .setCompareEnable(VK_FALSE)
        .setCompareOp(vk::CompareOp::eAlways)
        .setMipmapMode(GetVulkanMipmapMode(desc.mipmap_mode))
        .setMipLodBias(0.0f)
        .setMinLod(0.0f)
        // Allow sampling all mip levels. Using VK_LOD_CLAMP_NONE (1000.0f) so that
        // SampleLevel's lod argument is not clamped to mip 0. This is essential for
        // HZB-based screen-space ray tracing (SSRT) and any mip-level-dependent sampling.
        // (Previously hardcoded to 0.0f from an early prototype that had no mip support.)
        .setMaxLod(vk::LodClampNone)
    );
}

VulkanSampler::~VulkanSampler() {
    auto device = GetVulkanRHI()->GetDevice();
    device.destroySampler(vk_sampler_);
}

void * VulkanSampler::GetAPIHandle() const {
    return (void*)vk_sampler_;
}

void VulkanSampler::SetName(const std::string& name) {
    RHIResource::SetName(name);
#if MI_ENABLE_RHI_OBJECT_NAMING
    auto device = GetVulkanRHI()->GetDevice();
    vk::DebugUtilsObjectNameInfoEXT name_info{
        vk::ObjectType::eSampler,
        reinterpret_cast<uint64_t>(static_cast<VkSampler>(vk_sampler_)),
        name.c_str()
    };
    device.setDebugUtilsObjectNameEXT(name_info);
#endif
}

VulkanSyncPoint::VulkanSyncPoint() {
    auto device = GetVulkanRHI()->GetDevice();
    vk_fence_ = device.createFence({});
}

void VulkanSyncPoint::Wait() {
    assert(IsRenderThread());
    assert(can_be_waited_);
    // Wait for command buffer submission first.
    submission_sem_.acquire();
    auto dev = GetVulkanRHI()->GetDevice();
    [[maybe_unused]] auto ret = dev.waitForFences({vk_fence_}, VK_TRUE, 2000 * 1000 * 1000); // 500 ms timeout
    mi_check(ret == vk::Result::eSuccess, "Failed to wait for fence.");
    can_be_waited_ = false;
}

VulkanSyncPoint::~VulkanSyncPoint() {
    auto dev = GetVulkanRHI()->GetDevice();
    dev.destroy(vk_fence_);
}

void VulkanSyncPoint::Reset() {
    assert(IsRenderThread());
    auto dev = GetVulkanRHI()->GetDevice();
    dev.resetFences({vk_fence_});
    can_be_waited_ = true;
}

void VulkanSyncPoint::NotifySubmission() {
    CHECK_RHI_THREAD();
    assert(can_be_waited_);
    submission_sem_.release();
}

void *VulkanSyncPoint::GetAPIHandle() const {
    return (void*)vk_fence_;
}

void VulkanSyncPoint::SetName(const std::string& name) {
    RHIResource::SetName(name);
#if MI_ENABLE_RHI_OBJECT_NAMING
    GetVulkanRHI()->GetDevice().setDebugUtilsObjectNameEXT(
        vk::DebugUtilsObjectNameInfoEXT()
        .setObjectType(vk::ObjectType::eFence)
        .setObjectHandle(reinterpret_cast<uint64_t>(static_cast<VkFence>(vk_fence_)))
        .setPObjectName(name.c_str())
    );
#endif
}

VulkanTimestamp::~VulkanTimestamp() {

}

uint64_t VulkanTimestamp::QueryTimestamp() const {
#if MI_ENABLE_TIMESTAMP
    auto rhi = GetVulkanRHI();
    uint64_t value = 0;
    // Wait for the timestamp to be available and read it as 64-bit
    auto res = rhi->GetDevice().getQueryPoolResults(
        rhi->GetTimestampQueryPool(),
        query_index_,
        1,
        sizeof(uint64_t),
        &value,
        sizeof(uint64_t),
        vk::QueryResultFlagBits::eWait | vk::QueryResultFlagBits::e64
    );
    mi_warning(res == vk::Result::eSuccess, "Failed to get timestamp query result ({}).", vk::to_string(res));
    if (res != vk::Result::eSuccess) return UINT64_MAX;
    // Mask to the hardware-supported valid bits
    auto valid_bits = std::min(rhi->GetDeviceProperties().timestamp_valid_bits, 64u);
    if (valid_bits < 64) {
        const uint64_t mask = (valid_bits == 0) ? 0ull : ((1ull << valid_bits) - 1ull);
        if (value != UINT64_MAX) value &= mask;
    }
    return value;
#else
    mi_warning(true, "Querying timestamp returns UINT64_MAX when MI_ENABLE_TIMESTAMP is disabled.");
    return UINT64_MAX;
#endif
}

#if MI_ENABLE_TIMESTAMP
namespace {

// The timestamps to query, sorted into ranges of consecutive query indices so
// that each range is one vk::getQueryPoolResults call.
struct TimestampQueryPlan {
    std::vector<uint32_t> query_indices;
    std::vector<uint32_t> query_rank_indirection;
    std::vector<std::pair<uint32_t, uint32_t>> continuous_ranges;
};

TimestampQueryPlan PlanTimestampQuery(std::span<RHITimestamp *> timestamps) {
    TimestampQueryPlan plan;
    plan.query_indices.reserve(timestamps.size());
    plan.query_rank_indirection.reserve(timestamps.size());
    for (auto [i, ts] : std::views::enumerate(timestamps)) {
        auto vk_ts = static_cast<VulkanTimestamp *>(ts);
        plan.query_indices.push_back(vk_ts->GetQueryIndex());
        plan.query_rank_indirection.push_back((uint32_t)i);
    }
    // Indirect sorting
    std::sort(plan.query_rank_indirection.begin(), plan.query_rank_indirection.end(),
        [&](uint32_t a, uint32_t b) {
            return plan.query_indices[a] < plan.query_indices[b];
        }
    );
    // Check for continuity
    uint32_t continuous_start = 0;
    for (size_t i = 1; i < plan.query_indices.size(); i++) {
        if (plan.query_indices[plan.query_rank_indirection[i]] != plan.query_indices[plan.query_rank_indirection[i - 1]] + 1) {
            // Break in continuity
            plan.continuous_ranges.push_back({continuous_start, (uint32_t)(i - 1)});
            continuous_start = (uint32_t)i;
        }
    }
    if (!plan.query_indices.empty()) {
        plan.continuous_ranges.push_back({continuous_start, (uint32_t)(plan.query_indices.size() - 1)});
    }
    return plan;
}

// Runs on the RHI thread. `wait` blocks the device until the queries complete;
// otherwise a query that has not completed reads as UINT64_MAX.
// Vulkan layout for eWithAvailability: (value, availability) for each query.
std::vector<uint64_t> ExecuteTimestampQuery(const TimestampQueryPlan & plan, bool wait) {
    auto rhi = GetVulkanRHI();
    std::vector<uint64_t> results(plan.query_indices.size(), UINT64_MAX);
    for (auto r : plan.continuous_ranges) {
        auto count = r.second - r.first + 1;
        if (count == 0) continue;

        std::vector<uint64_t> values;
        vk::QueryResultFlags flags = vk::QueryResultFlagBits::e64;
        if (wait) {
            values.resize(count);
            flags |= vk::QueryResultFlagBits::eWait;
        } else {
            values.resize(count * 2);
            flags |= vk::QueryResultFlagBits::eWithAvailability;
        }

        auto res = rhi->GetDevice().getQueryPoolResults(
            rhi->GetTimestampQueryPool(),
            plan.query_indices[plan.query_rank_indirection[r.first]],
            count,
            sizeof(uint64_t) * values.size(),
            values.data(),
            sizeof(uint64_t) * (wait ? 1 : 2),
            flags
        );

        if (wait) {
            mi_warning(res == vk::Result::eSuccess, "Failed to get timestamp query result ({}).", vk::to_string(res));
            for (size_t i = 0; i < count; i++) {
                results[plan.query_rank_indirection[r.first + i]] =
                    res == vk::Result::eSuccess ? values[i] : UINT64_MAX;
            }
        } else {
            // Non-blocking: ok if not ready. vk::Result may be eSuccess or eNotReady.
            mi_warning(res == vk::Result::eSuccess || res == vk::Result::eNotReady,
                "Failed to get timestamp query result ({}).", vk::to_string(res));
            for (size_t i = 0; i < count; i++) {
                const uint64_t available = values[i * 2 + 1];
                results[plan.query_rank_indirection[r.first + i]] = available ? values[i * 2] : UINT64_MAX;
            }
        }
    }

    // Mask to the hardware-supported valid bits
    auto valid_bits = std::min(rhi->GetDeviceProperties().timestamp_valid_bits, 64u);
    if (valid_bits < 64) {
        const uint64_t mask = (valid_bits == 0) ? 0ull : ((1ull << valid_bits) - 1ull);
        for (auto & value : results) {
            if (value != UINT64_MAX) value &= mask;
        }
    }
    return results;
}

} // namespace
#endif

std::vector<uint64_t> VulkanRHI::QueryTimestamps(std::span<RHITimestamp *> timestamps,
    RHITimestampQueryMode mode) {
#if MI_ENABLE_TIMESTAMP
    if (mode == RHITimestampQueryMode::kNonBlocking) return QueryTimestampsAsync(timestamps).get();
    return EnqueueRHIThreadResultTask([plan = PlanTimestampQuery(timestamps)]() {
        return ExecuteTimestampQuery(plan, true);
    }).get();
#else
    mi_warning(true, "Querying timestamp returns UINT64_MAX when MI_ENABLE_TIMESTAMP is disabled.");
    return std::vector<uint64_t>(timestamps.size(), UINT64_MAX);
#endif
}

std::future<std::vector<uint64_t>> VulkanRHI::QueryTimestampsAsync(std::span<RHITimestamp *> timestamps) {
#if MI_ENABLE_TIMESTAMP
    return EnqueueRHIThreadResultTask([plan = PlanTimestampQuery(timestamps)]() {
        return ExecuteTimestampQuery(plan, false);
    });
#else
    mi_warning(true, "Querying timestamp returns UINT64_MAX when MI_ENABLE_TIMESTAMP is disabled.");
    std::promise<std::vector<uint64_t>> promise;
    promise.set_value(std::vector<uint64_t>(timestamps.size(), UINT64_MAX));
    return promise.get_future();
#endif
}



MI_NAMESPACE_END