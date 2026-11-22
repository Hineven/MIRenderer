/*
 * Created: 2026/11/21
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "core/infra.h"
#include "infra_impl/infra.h"
#include "renderer/mi_async_streamer.h"
#include "rhi/rhi.h"
#include "rhi/rhi_buffer.h"
#include "rhi/rhi_thread.h"
#include "rhi/vk/vk_export.h"

namespace {

std::vector<std::byte> MakeBytes(size_t size, uint32_t seed) {
    std::vector<std::byte> result(size);
    for (size_t i = 0; i < size; ++i)
        result[i] = static_cast<std::byte>((seed + i * 37) & 0xff);
    return result;
}

void RunAsyncStreamerSmoke(bool force_transfer_queue_fallback) {
    using namespace mi;
    TransferInfra(std::make_unique<MyInfra>());
    GetInfra().Init();
    SetCurrentThreadType(ThreadType::kRenderThread);
    VulkanRHICreateInfo create_info {};
    create_info.force_transfer_queue_fallback = force_transfer_queue_fallback;
    RHI::InitializeSingleton(RHIType::kVulkan, &create_info);
    [[maybe_unused]] const uint64_t baseline_resource_count = RHIResource::GetLivingRHIResourceCount();
    if (force_transfer_queue_fallback)
        EXPECT_FALSE(RHI::Get().IsTransferQueueDedicated());

    {
        AsyncStreamer streamer;
        streamer.Init({64, 2, 512});

        auto make_destination = [](size_t size) {
            return RHI::Get().CreateBuffer(RHIBufferDesc {
                .size = size,
                .usage = RHIBufferUsageFlagBits::kStorage,
                .queue_sharing = RHIBufferQueueSharingMode::kConcurrent
            });
        };
        auto direct_dst = make_destination(32);
        auto large_a_dst = make_destination(120);
        auto large_b_dst = make_destination(80);
        auto small_dst = make_destination(16);
        auto orphan_dst = make_destination(16);
        auto direct_source = MakeBytes(32, 3);
        auto large_a_source = MakeBytes(120, 71);
        auto large_b_source = MakeBytes(80, 193);
        auto small_source = MakeBytes(16, 29);
        auto orphan_source = MakeBytes(16, 241);

        AsyncUploadDesc direct_uploads[] = {{
            direct_dst->GetSpan(),
            std::span<const std::byte>(direct_source.data(), direct_source.size())
        }};
        auto direct = streamer.TryUpload(direct_uploads, AsyncStreamCachePolicy::kNoCache);
        ASSERT_TRUE(direct);
        EXPECT_FALSE(direct->IsReady());

        AsyncUploadDesc large_uploads[] = {
            {large_a_dst->GetSpan(), std::span<const std::byte>(large_a_source.data(), large_a_source.size())},
            {large_b_dst->GetSpan(), std::span<const std::byte>(large_b_source.data(), large_b_source.size())}
        };
        auto large = streamer.TryUpload(large_uploads);
        ASSERT_TRUE(large);

        AsyncUploadDesc small_uploads[] = {{
            small_dst->GetSpan(),
            std::span<const std::byte>(small_source.data(), small_source.size())
        }};
        EXPECT_FALSE(streamer.TryUpload(small_uploads, AsyncStreamCachePolicy::kNoCache));
        auto small = streamer.TryUpload(small_uploads);
        ASSERT_TRUE(small);

        AsyncUploadDesc orphan_uploads[] = {{
            orphan_dst->GetSpan(),
            std::span<const std::byte>(orphan_source.data(), orphan_source.size())
        }};
        auto orphan = streamer.TryUpload(orphan_uploads);
        ASSERT_TRUE(orphan);
        orphan_dst.SafeRelease();

        for (uint32_t frame = 0; frame < 64
            && (!direct->IsReady() || !large->IsReady() || !small->IsReady() || !orphan->IsReady()); ++frame) {
            streamer.Flush();
            RHI::Get().AdvanceFrame().wait();
            streamer.Tick();
        }
        ASSERT_TRUE(direct->IsReady());
        ASSERT_TRUE(large->IsReady());
        ASSERT_TRUE(small->IsReady());
        ASSERT_TRUE(orphan->IsReady());

        constexpr size_t kReadbackSize = 32 + 120 + 80 + 16;
        auto readback = RHI::Get().CreateBuffer(kReadbackSize, RHIBufferUsageFlagBits::kReadback);
        auto & transfer = RHI::Get().GetTransferCommandQueue();
        size_t readback_offset = 0;
        for (auto * dst : {direct_dst.Raw(), large_a_dst.Raw(), large_b_dst.Raw(), small_dst.Raw()}) {
            transfer.CopyBuffer(dst->GetSpan(), readback->GetSpan(readback_offset, dst->GetBufferSize()));
            readback_offset += dst->GetBufferSize();
        }
        auto sync = RHI::Get().CreateSyncPoint();
        transfer.EnqueueTranslateAndSubmit(sync.Raw(), "AsyncStreamer smoke readback", true);
        sync->Wait();

        const auto * bytes = static_cast<const std::byte *>(readback->Map());
        EXPECT_EQ(0, std::memcmp(bytes, direct_source.data(), direct_source.size()));
        bytes += direct_source.size();
        EXPECT_EQ(0, std::memcmp(bytes, large_a_source.data(), large_a_source.size()));
        bytes += large_a_source.size();
        EXPECT_EQ(0, std::memcmp(bytes, large_b_source.data(), large_b_source.size()));
        bytes += large_b_source.size();
        EXPECT_EQ(0, std::memcmp(bytes, small_source.data(), small_source.size()));
    }

    RHI::Get().AdvanceFrame().wait();
#ifndef NDEBUG
    EXPECT_EQ(baseline_resource_count, RHIResource::GetLivingRHIResourceCount());
#endif
    RHI::DestroySingleton();
    GetInfra().Shutdown();
    DestroyInfra();
}

} // namespace

TEST(RendererAsyncStreamerTest, CachedAndSlicedUpload) {
    RunAsyncStreamerSmoke(false);
}

TEST(RendererAsyncStreamerTest, CachedAndSlicedUploadFallback) {
    RunAsyncStreamerSmoke(true);
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
