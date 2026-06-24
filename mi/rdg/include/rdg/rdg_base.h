/*
 * Created: 2024/9/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_RDG_H
#define MI_RDG_H

#include <functional>
#include "core/common.h"
#include "core/base.h"
#include "rdg/rdg_fwd.h"
#include "rhi/rhi_types.h"
#include "rhi/rhi_type_helpers.h"
MI_NAMESPACE_BEGIN
// A resource that is imported into / exist only within a render graph
// Only the render thread can access its references, so no need for thread-safe reference counting.
class RDGResource : public NonCopyable, public NonMovable, public RefCounted<false> {
public:
#ifndef NDEBUG
    uint32_t canary_ = MI_DEBUG_CANARY;
    FORCEINLINE bool IsCanaryAlive () const {
        return canary_ == MI_DEBUG_CANARY;
    }
#endif
    friend class RDGResourcePool;
    friend class RenderGraph;
    RDGResource () ;
    virtual ~RDGResource () ;
    // Get the hash value for mapping RDG resources to RHI resources. (classify resources)
    virtual uint32_t GetResourceClassHash () const = 0;
    // Release the underlying RHI resource to the pool
    virtual void ReleaseRHI () = 0;
    // Request the underlying RHI resource from the pool
    virtual void RequestRHI (RDGResourcePool * pool) = 0;

    FORCEINLINE bool IsImported () const {return flags_ & RDGResourceFlagBits::kImported;}

    // This should never be called internally by the RDG or in pass lambdas!
    FORCEINLINE void SetExport (bool should_export = true) {
        assert(!RDG_IsInRDGExecution() && execution_ref_counter <= 1);
        if (should_export) {
            flags_ = flags_ | RDGResourceFlagBits::kExport;
            // Set the execution_ref_counter to 1, so that the resource will not be evicted from the pool.
            execution_ref_counter = 1;
        } else {
            flags_ = flags_ & ~RDGResourceFlagBits::kExport;
            execution_ref_counter = 0;
        }
    }
    FORCEINLINE RDGResourceFlags GetFlags () const {return flags_;}

    // Access tracking uses a "working copy / committed copy" model:
    //   - The per-resource fields below are the WORKING COPY: read by barrier placement
    //     (rdg.cpp) and mutated by Use() as the resource is consumed by passes.
    //   - The allocation's last_* fields are the COMMITTED COPY: the tail state that
    //     persists across frames and through aliasing handoff.
    // Binding (working <- committed) happens lazily on first access via BindIfNeeded(),
    // which is called by the barrier loop in RenderGraph::Execute() before reading
    // GetReadStages()/GetWriteStages()/GetReadAccess()/GetWriteAccess(). Writeback
    // (committed <- working) happens in RecycleResource() when the resource is released.
    // This split fixes intra-frame aliasing: when A and B share an allocation, A's
    // RecycleResource commits A's final state to the allocation before B's BindIfNeeded
    // (guaranteed by pass topological order — A.last_pass < B.first_pass), so B binds
    // the correct A-final state instead of the stale previous-frame state.
    virtual void BindIfNeeded () = 0;

    FORCEINLINE RHIPipelineStageFlags GetReadStages () const { return read_stages_; }
    FORCEINLINE RHIPipelineStageFlags GetWriteStages () const { return write_stages_; }
    FORCEINLINE RHIGPUAccessFlags GetReadAccess () const { return read_access_; }
    FORCEINLINE RHIGPUAccessFlags GetWriteAccess () const { return write_access_; }
    // Update RDG resource tracking after manual RHI usage. If you're using it as RDG
    // shader parameters or added to RDG pass resource accesses, you don't need to call this explicitly.
    FORCEINLINE void Use (RHIPipelineStageFlags stages, RHIGPUAccessFlags usage) {
        if (usage & RHIGPUAccessFlagBits::kWrite) {
            // Reset the "un-barriered" read access, because a xx-w barrier is assumed to be placed before Use(write).
            // Because a write access will always be barrier by following acceses, successive barriers will form
            // a "barrier-chain" to ensure correct memory order.
            read_stages_ = RHIPipelineStageFlagBits::kNone;
            read_access_ = RHIGPUAccessFlagBits::kNone;
            write_stages_ = stages;
            write_access_ = GetWriteAccessFlags(usage);
        }
        if (usage & RHIGPUAccessFlagBits::kRead) {
            read_stages_ = read_stages_ | stages;
            read_access_ = read_access_ | GetReadAccessFlags(usage);
        }
    }

protected:

    // Number of passes that this resource is used in. Should only be used internally by RDG Execute().
    uint32_t execution_ref_counter {0};

    RDGResourceFlags flags_ {};
    // The pool that allocated RHI resources for this render graph resource
    TRef<RDGResourcePool> pool_;

    // WORKING COPY of access state — bound from the allocation's last_* on first use
    // (BindIfNeeded), written back on release (RecycleResource). See the comment on
    // BindIfNeeded() above for the full model.
    RHIPipelineStageFlags read_stages_ {};
    RHIPipelineStageFlags write_stages_ {};
    RHIGPUAccessFlags  read_access_ {};
    RHIGPUAccessFlags  write_access_ {};
    bool state_bound_ {false};
};

FORCEINLINE RDGPassType GetRDGPassType (RHIPipelineType type) {
    switch (type) {
        case RHIPipelineType::kGraphics: return RDGPassType::kGraphics;
        case RHIPipelineType::kCompute: return RDGPassType::kCompute;
        case RHIPipelineType::kRayTracing: return RDGPassType::kRayTracing;
        default:
            assert(false && "Not implemented");
            return RDGPassType::kMax;
    }
}

const char * ToCString (RDGPassType type) ;

template<CPointerType T>
FORCEINLINE bool RDGParameter_IsUnsetPointer (T ptr) {
    return reinterpret_cast<uint64_t>(ptr) == RDGParameter_UnsetPointer;
}

template<CMemTrivial T>
    struct BufferPtrOrValue {
    union {
        RDGBuffer * buffer;
        T value;
    };
    bool is_buffer;
    FORCEINLINE BufferPtrOrValue(T v) : value(v), is_buffer(false) {}
    FORCEINLINE BufferPtrOrValue(RDGBuffer * buf) : buffer(buf), is_buffer(true) {}
};

typedef BufferPtrOrValue<uint32_t> BufferPtrOrUint; // Commonly used for indirect command generation
typedef BufferPtrOrValue<uint64_t> BufferPtrOrUint64; // Used for device address
typedef BufferPtrOrValue<float> BufferPtrOrFloat;

MI_NAMESPACE_END
#endif //MI_RDG_H
