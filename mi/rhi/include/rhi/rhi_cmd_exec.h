/*
 * Created: 2024/7/7
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MIRENDERER_RHI_CMD_EXEC_H
#define MIRENDERER_RHI_CMD_EXEC_H

#include "rhi/rhi_common.h"
#include "rhi/rhi_cmd.h"

MI_NAMESPACE_BEGIN

void SetIsRHIThread (bool is_rhi_thread) ;

// RHICommandExecutor is the interface for actually translating RHI commands.
// Implement this interface in the RHI backend.
class RHICommandExecutorInterface {
public:
    virtual ~RHICommandExecutorInterface() = default;
    virtual void RHIClearTexture (RHICommandQueueBase * buffer, RHICommandClearTexture * cmd) = 0;
    virtual void RHIClearBuffer (RHICommandQueueBase * buffer, RHICommandClearBuffer * cmd) = 0;
    virtual void RHICopyBufferToTexture (RHICommandQueueBase * buffer, RHICommandCopyBufferToTexture * cmd) = 0;
    virtual void RHICopyTextureToBuffer (RHICommandQueueBase * buffer, RHICommandCopyTextureToBuffer * cmd) = 0;
    virtual void RHICopyBuffer (RHICommandQueueBase * buffer, RHICommandCopyBuffer * cmd) = 0;
    virtual void RHICopyTexture (RHICommandQueueBase * buffer, RHICommandCopyTexture * cmd) = 0;
    virtual void RHIBlitTexture (RHICommandQueueBase * buffer, RHICommandBlitTexture * cmd) = 0;
    virtual void RHIBeginRendering (RHICommandQueueBase * cmd, RHICommandBeginRendering * begin_rendering) = 0;
    virtual void RHIEndRendering (RHICommandQueueBase * cmd, RHICommandEndRendering * end_rendering) = 0;
    virtual void RHIDraw (RHICommandQueueBase * buffer, RHICommandDraw * cmd) = 0;
    virtual void RHIDrawIndexed (RHICommandQueueBase * buffer, RHICommandDrawIndexed * cmd) = 0;
    virtual void RHIDrawIndirect (RHICommandQueueBase * cmd, RHICommandDrawIndirect * draw_indirect) = 0;
    virtual void RHIDrawIndexedIndirect (RHICommandQueueBase * cmd, RHICommandDrawIndexedIndirect * draw_indexed_indirect) = 0;
    virtual void RHIDispatch (RHICommandQueueBase * buffer, RHICommandDispatch * cmd) = 0;
    virtual void RHIDispatchIndirect (RHICommandQueueBase * cmd, RHICommandDispatchIndirect * dispatch_indirect) = 0;
    virtual void RHIBindGraphicsPipeline (RHICommandQueueBase * buffer, RHICommandBindGraphicsPipeline * cmd) = 0;
    // This is the super-set for scissor update, .... etc
    virtual void RHIUpdateDrawState(RHICommandQueueBase * cmd, RHICommandSetScissor * set_scissor) = 0;
    virtual void RHIUpdateDrawState(RHICommandQueueBase * cmd, RHICommandSetViewport * set_viewport) = 0;
    virtual void RHIUpdateDrawState(RHICommandQueueBase * cmd, RHICommandSetCullMode * set_cull_mode) = 0;
    virtual void RHIUpdateDrawState(RHICommandQueueBase * cmd, RHICommandUpdateDrawState * update_draw_state) = 0;
    virtual void RHIBindComputePipeline (RHICommandQueueBase * buffer, RHICommandBindComputePipeline * cmd) = 0;
    virtual void RHICreateSignatureParameterTables (RHICommandQueueBase * buffer, RHICommandCreateSignatureParameterTables * cmd) = 0;
    virtual void RHIBindSignatureParameterTable (RHICommandQueueBase * buffer, RHICommandBindSignatureParameterTable * cmd) = 0;
    virtual void RHIBindVertexBuffer (RHICommandQueueBase * buffer, RHICommandBindVertexBuffer * cmd) = 0;
    virtual void RHIPushConstants (RHICommandQueueBase * buffer, RHICommandPushConstants * cmd) = 0;
    virtual void RHIMemoryBarrier (RHICommandQueueBase * buffer, RHICommandMemoryBarrier * cmd) = 0;
    virtual void RHITextureBarrier (RHICommandQueueBase * buffer, RHICommandTextureBarrier * cmd) = 0;
    virtual void RHIBufferBarriers (RHICommandQueueBase * buffer, RHICommandBufferBarrier * cmd) = 0;
    virtual void RHICombinedBarriers (RHICommandQueueBase * buffer, RHICommandBarriers * cmd) = 0;
    virtual void RHIDebugMarkerBegin (RHICommandQueueBase * buffer, RHICommandDebugMarkerBegin * cmd) = 0;
    virtual void RHIDebugMarkerEnd (RHICommandQueueBase * buffer, RHICommandDebugMarkerEnd * cmd) = 0;
    virtual void RHIDebugMarkerInsert (RHICommandQueueBase * buffer, RHICommandDebugMarkerInsert * cmd) = 0;
    virtual void RHIInsertTimestamp (RHICommandQueueBase * buffer, RHICommandInsertTimestamp * cmd) = 0;

    // Ray tracing commands
    virtual void RHIBuildAccelerationStructure(RHICommandQueueBase *cmd, RHICommandBuildAccelerationStructure *build_acceleration_structure) = 0;
    virtual void RHIQueryAccelerationStructureSerializationSizes(
        RHICommandQueueBase * cmd, RHICommandQueryAccelerationStructureSerializationSizes * query) = 0;
    virtual void RHISerializeAccelerationStructures(
        RHICommandQueueBase * cmd, RHICommandSerializeAccelerationStructures * serialize) = 0;
    virtual void RHIDeserializeAccelerationStructures(
        RHICommandQueueBase * cmd, RHICommandDeserializeAccelerationStructures * deserialize) = 0;
    virtual void RHIBuildPartitionedTLAS(RHICommandQueueBase *cmd, RHICommandBuildPartitionedTLAS *build_ptlas) = 0;
    virtual void RHIBindRayTracingPipeline(RHICommandQueueBase *cmd, RHICommandBindRayTracingPipeline *bind_ray_tracing_pipeline) = 0;
    virtual void RHIBindShaderBindingTable(RHICommandQueueBase *cmd, RHICommandBindShaderBindingTable *bind_shader_binding_table) = 0;
    virtual void RHIDispatchRays(RHICommandQueueBase *cmd, RHICommandDispatchRays *dispatch_rays) = 0;
    virtual void RHIDispatchRaysIndirect(RHICommandQueueBase *cmd, RHICommandDispatchRaysIndirect *dispatch_rays_indirect) = 0;
    virtual void RHIDispatchRaysIndirect2(RHICommandQueueBase *cmd, RHICommandDispatchRaysIndirect2 *dispatch_rays_indirect) = 0;
    virtual void RHIAcclerationStructureBarriers(RHICommandQueueBase * cmd, RHICommandAccelerationStructureBarrier *barrier) = 0;
    virtual void RHIPartitionedTLASBarriers(RHICommandQueueBase * cmd, RHICommandPartitionedTLASBarrier *barrier) = 0;

    // Submit translated commands using a checkpoint reserved when the RHI task was enqueued.
    virtual void RHISubmitCommandBuffer (
        RHICommandQueueBase * buffer, RHIQueueCheckpoint checkpoint,
        const RHIQueueSubmitDesc & desc) = 0;
    // End the frame, enqueue a present command.
    virtual void RHIFrameEnd (
        RHICommandQueueBase * buffer, RHISyncPoint * sync, RHIQueueCheckpoint checkpoint) = 0;

    // Map a logical queue role to its native submission sequence.
    virtual RHIQueueSubmissionContext * GetQueueSubmissionContext (RHICommandQueueType type) = 0;
    virtual void RHIPollQueueCheckpoint (RHIQueueCheckpoint checkpoint) = 0;
    virtual void RHIWaitQueueCheckpoint (RHIQueueCheckpoint checkpoint) = 0;

    // Poll the queue timeline and release command references for completed submissions.
    virtual void RHIPollCommandQueueRetirement (RHICommandQueueBase * buffer) = 0;

    // Get the current native command buffer handle for the given queue type.
    // Returns nullptr if the backend does not support this or no command buffer is currently being recorded.
    virtual void * GetCurrentNativeCommandBuffer (RHICommandQueueType type) { return nullptr; }

};

MI_NAMESPACE_END

#endif //MIRENDERER_RHI_CMD_EXEC_H
