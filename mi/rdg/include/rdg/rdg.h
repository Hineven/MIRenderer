/*
 * Created: 2025/2/28
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef RDG_H
#define RDG_H

#include <future>
#include <map>
#include "rdg_base.h"
#include "rdg_resource.h"
#include "rhi/rhi.h"

MI_NAMESPACE_BEGIN

struct RDGShaderParamInfo;
struct RDGShaderParamStructAndSizeInfo;
class RDGShader;
class RDGPass;

struct RDGTimePeriod {
    std::vector<std::string> class_names;
    std::string pass_name;
    float duration {}; // Seconds
};

// Profiling context produced by a RenderGraph execution.
// It owns the recorded timestamp queries and can be resolved later (typically next frame)
// to avoid blocking QueryResult reads during the frame's RDG execution.
class RDGProfilingContext : public RefCounted<> {
public:
    RDGProfilingContext() = default;

    // Try resolving time periods. In non-blocking mode, this returns false if any timestamp is not ready yet.
    // On success, out_periods will be filled with resolved durations.
    bool ResolveTimestampPeriods(std::vector<RDGTimePeriod> & out_periods,
        RHI & rhi,
        RHI::RHITimestampQueryMode mode);

    // Two-step non-blocking resolve. The query is served by the RHI thread after
    // the tasks queued before the call, so a query issued at the end of a frame
    // is complete after the next frame-overlap wait without a host-side wait.
    // The context keeps its timestamps alive until FinishResolveTimestamps
    // returns true.
    void BeginResolveTimestamps(RHI & rhi);
    // Returns false while the query is pending or a timestamp is not ready.
    bool FinishResolveTimestamps(std::vector<RDGTimePeriod> & out_periods, RHI & rhi);

    FORCEINLINE bool IsValid() const { return !marker_timestamps_.empty(); }

private:
    friend class RenderGraph;

    std::vector<RHITimestampRef> marker_timestamps_;
    std::vector<RDGTimePeriod> marker_periods_;
    std::future<std::vector<uint64_t>> timestamp_query_;
};

typedef TRef<RDGProfilingContext> RDGProfilingContextRef;

class RenderGraph : public RefCounted<> {
public:
    ~RenderGraph();
    void Execute (RDGResourcePool * pool, RHISyncPoint * sync_point = nullptr) ;
    friend class RenderGraphBuilder;

    struct RDGUniformBufferPtr {
        RDGBuffer * buffer {};
        size_t offset;
    };
    // Used for running passes to query underlying uniform buffers with parameter struct pointers
    FORCEINLINE RDGUniformBufferPtr GetUniformBufferForParameterStruct (const void * ptr) const {
        auto it = param_ptr_to_uniform_buffer_segment_.find(ptr);
        if (it == param_ptr_to_uniform_buffer_segment_.end()) {
            return {};
        }
        return {uniform_buffer_.Raw(), it->second.offset};
    }
    FORCEINLINE const std::string & GetName () {return name_;}

    // Timestamp profiling context for this graph execution (depends on ENABLE_TIMESTAMP_PROFILING).
    RDGProfilingContextRef GetProfilingContext () const { return profiling_context_; }

protected:
    RenderGraph(const std::string & name) ;

    std::vector<std::unique_ptr<RDGPass>> passes_;
    struct Edge {
        int src_pass_index;
        int dst_pass_index;
        int next_edge;
    };
    std::vector<int>  pass_node_heads_;
    std::vector<Edge> edges_;
    std::vector<int>  num_pass_predecessors_;

    struct UniformBufferSegment {
        size_t offset;
        const RDGShaderParamInfo * param_info;
    };
    // Used to query uniform buffer offsets according to parameter structs when running the graph.
    std::map<const void*, UniformBufferSegment> param_ptr_to_uniform_buffer_segment_;
    // The uniform buffer that holds all the uniform data for all the passes.
    TRef<RDGBuffer> uniform_buffer_;

    // Temporary memory allocator (transferred from the RDG builder)
    std::unique_ptr<TOneTimeLinearAllocator<>> allocator_;

    // Graph name. For debugging purposes.
    std::string name_;

    // Timestamps. For profiling.
    RDGProfilingContextRef profiling_context_ {};
};

typedef TRef<RenderGraph> RenderGraphRef;

MI_NAMESPACE_END

#endif //RDG_H
