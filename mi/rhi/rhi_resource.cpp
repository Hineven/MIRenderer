/*
 * Created: 2024/9/15
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "core/infra.h"
#include "rhi/rhi.h"
#include "rhi/rhi_resource.h"
#include "core/util/queue.h"
#include "include/rhi/rhi_bindless.h"

MI_NAMESPACE_BEGIN

static std::atomic<uint64_t> g_living_rhi_resource_counter {0};

uint64_t RHIResource::GetLivingRHIResourceCount() {
#ifndef NDEBUG
    return g_living_rhi_resource_counter.load();
#else
    return 0;
#endif
}

RHIResource::RHIResource() {
#ifndef NDEBUG
    assert(GetCurrentThreadType() != ThreadType::kUnknown);
    owner_thread_ = GetCurrentThreadType();
    g_living_rhi_resource_counter.fetch_add(1);
#endif
}

RHIResource::~RHIResource () {
    // Make TRef compile
    mi_assert(cmd_ref_count_.load(std::memory_order_acquire) == 0,
              "Destroying an RHI resource while GPU commands still reference it.");
#ifndef NDEBUG
    g_living_rhi_resource_counter.fetch_sub(1);
#endif
}

void RHIResource::QueueForDeletion() {
    VerifyOwnerThread();
    CHECK_THREAD(ThreadType::kRenderThread, ThreadType::kTaskGraphWorkerThread);
    mi_check(!IsRHIThread(),
        "RHI thread must not drop the last TRef of an RHI resource; "
        "command references should use IncCmdRef/DecCmdRef instead.");
    mi_check(RHI::HasSingleton(), "Potentially deleting a resource after RHI shutdown.");
    // Entering the retirement channel marks the end of the host TRef lifetime.
    // Actual destruction waits for cmd_ref_count_ to reach zero on the RHI thread.
    RHI::Get().AddResourcePendingForDeletion(this);
}

void RHIResource::SetName([[maybe_unused]] const std::string & name) {
#if MI_ENABLE_RHI_OBJECT_NAMING
    name_ = name;
#endif
}

float RHITimestamp::QueryTimestampInSeconds() const {
    float period = RHI::Get().GetDeviceProperties().timestamp_period;
    return float(double(QueryTimestamp()) * period * 1e-9f);
}


MI_NAMESPACE_END