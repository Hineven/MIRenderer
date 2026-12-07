/*
 * Created: 2026/12/07
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_translucent.h"
#include "r_view_common.h"

#include <algorithm>
#include <cstring>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_cmd.h>
#include <rdg/rdg_helper.h>
#include <rdg/rdg_shader.h>
#include <renderer/mi_renderer.h>
#include <renderer/mi_renderer_view.h>
#include <renderer/r_geometry_buffer.h>
#include <renderer/util/radix_sort.h>
#include <rhi/rhi.h>

MI_NAMESPACE_BEGIN

namespace {
CVar<int> CVar_TranslucentCapacityOverride(
    "r.translucent.capacity_override",
    "Debug override for the translucent primitive capacity. 0 uses delayed-feedback resizing.",
    0
);

uint32_t RoundTranslucentCapacityUp(uint64_t value) {
    constexpr uint32_t granularity = TranslucentViewData::kCapacityGranularity;
    const uint64_t rounded = (value + granularity - 1) / granularity * granularity;
    return static_cast<uint32_t>(std::min<uint64_t>(rounded,
        TranslucentViewData::kMaximumPrimitiveCapacity));
}
}

void TranslucentViewData::BeginFrame(uint64_t frame_index) {
    ResolveReadback(frame_index);
    const int capacity_override = CVar_TranslucentCapacityOverride.Get();
    if (capacity_override > 0) {
        primitive_capacity = static_cast<uint32_t>(std::clamp(capacity_override, 1,
            static_cast<int>(kMaximumPrimitiveCapacity)));
    }
    primitives = nullptr;
    keys_a = keys_b = keys_c = nullptr;
    values_a = values_b = nullptr;
    requested_count = draw_count = readback = draw_command = nullptr;
}

void TranslucentViewData::ResolveReadback(uint64_t frame_index) {
    if (frame_index < 2) return;
    const uint64_t source_frame = frame_index - 2;
    auto & slot = readback_slots[source_frame % readback_slots.size()];
    if (slot.frame_index != source_frame || !slot.buffer) return;
    auto * mapped = static_cast<const TranslucentPrimitiveReadback *>(slot.buffer->Map());
    if (!mapped) return;
    const TranslucentPrimitiveReadback result = *mapped;
    slot.buffer->Unmap();
    last_readback = result;
    last_readback_frame = source_frame;

    if (result.Overflow && (last_overflow_log_frame == UINT64_MAX
        || source_frame - last_overflow_log_frame >= 120)) {
        MI_LOG(MIInfraLogType::kWarning,
            "Translucent primitive buffer overflow in frame {}: requested {}, written {}, capacity {}.",
            source_frame, result.Requested, result.Written, result.Capacity);
        last_overflow_log_frame = source_frame;
    }

    if (result.Requested > primitive_capacity) {
        const uint64_t grown = std::max<uint64_t>(
            primitive_capacity + primitive_capacity / 2,
            static_cast<uint64_t>(result.Requested) + result.Requested / 4);
        primitive_capacity = std::max(primitive_capacity, RoundTranslucentCapacityUp(grown));
        low_usage_frame_count = 0;
    } else if (result.Requested < primitive_capacity / 4
        && primitive_capacity > kInitialPrimitiveCapacity) {
        if (++low_usage_frame_count >= kShrinkDelayFrames) {
            const uint64_t retained = std::max<uint64_t>(kInitialPrimitiveCapacity,
                static_cast<uint64_t>(result.Requested) * 2);
            primitive_capacity = std::max(kInitialPrimitiveCapacity,
                RoundTranslucentCapacityUp(retained));
            low_usage_frame_count = 0;
        }
    } else {
        low_usage_frame_count = 0;
    }
}

TRef<RHIBuffer> TranslucentViewData::PrepareReadback(uint64_t frame_index) {
    auto & slot = readback_slots[frame_index % readback_slots.size()];
    if (!slot.buffer) {
        slot.buffer = RHI::Get().CreateBuffer(sizeof(TranslucentPrimitiveReadback),
            RHIBufferUsageFlagBits::kReadback);
        slot.buffer->SetName("Translucent Primitive Readback");
    }
    slot.frame_index = frame_index;
    return slot.buffer;
}

class FinalizeTranslucentPrimitivesShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(TranslucentPrimitiveCapacityUB, CapacityUB)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RequestedCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWDrawCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReadback)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWDrawCommand)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};
IMPLEMENT_RDG_COMPUTE_SHADER(FinalizeTranslucentPrimitivesShader,
    "mi/renderer/shaders/Translucent.hlsl", "FinalizeTranslucentPrimitives");

class GatherTranslucentDepthKeysShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWDrawCount)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, OrdinalSortedIndices)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, DepthKeys)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWOrderedDepthKeys)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};
IMPLEMENT_RDG_COMPUTE_SHADER(GatherTranslucentDepthKeysShader,
    "mi/renderer/shaders/Translucent.hlsl", "GatherTranslucentDepthKeys");

class DrawTranslucentShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, Primitives)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, SortedIndirection)
        SHADER_RESOURCE_PARAMETER(Texture2D, LiquidDepth)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RENDER_TARGET(PixelFormatType::kR16G16B16A16_FLOAT, Under,
            RDGShaderRenderTargetBlendingSettings{
                .blend_op = RHIBlendOpType::kBlendAdd,
                .src_blend = RHIBlendFactorType::kOne,
                .dst_blend = RHIBlendFactorType::kOneMinusSrcAlpha})
        SHADER_RENDER_TARGET(PixelFormatType::kR16G16B16A16_FLOAT, Front,
            RDGShaderRenderTargetBlendingSettings{
                .blend_op = RHIBlendOpType::kBlendAdd,
                .src_blend = RHIBlendFactorType::kOne,
                .dst_blend = RHIBlendFactorType::kOneMinusSrcAlpha})
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth, {})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        RDGShaderPipelineConfig config {};
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        config.depth_write_enabled = false;
        return config;
    }
};
IMPLEMENT_RDG_GRAPHICS_SHADER(DrawTranslucentShader,
    "mi/renderer/shaders/Translucent.hlsl", "DrawTranslucentVS", "DrawTranslucentPS");

void Renderer::Render_PrepareTranslucent(RendererView * view, RenderGraphBuilder & builder) {
    if (!view->translucent_ || !view->g_buffer_
        || !view->g_buffer_->T_under_ || !view->g_buffer_->T_front_) return;
    RDGSectionGuard section(builder, "Render_PrepareTranslucent");
    auto & translucent = *view->translucent_;
    const uint32_t capacity = translucent.primitive_capacity;
    const auto storage = RHIBufferUsageFlagBits::kStorage;
    translucent.primitives = builder.CreateBuffer(storage, sizeof(TranslucentPrimitive) * capacity);
    translucent.primitives->SetName("Translucent Primitives");
    translucent.keys_a = builder.CreateBuffer(storage, sizeof(uint32_t) * capacity);
    translucent.keys_a->SetName("Translucent Keys A");
    translucent.keys_b = builder.CreateBuffer(storage, sizeof(uint32_t) * capacity);
    translucent.keys_b->SetName("Translucent Keys B");
    translucent.keys_c = builder.CreateBuffer(storage, sizeof(uint32_t) * capacity);
    translucent.keys_c->SetName("Translucent Keys C");
    translucent.values_a = builder.CreateBuffer(storage, sizeof(uint32_t) * capacity);
    translucent.values_a->SetName("Translucent Values A");
    translucent.values_b = builder.CreateBuffer(storage, sizeof(uint32_t) * capacity);
    translucent.values_b->SetName("Translucent Values B");
    translucent.requested_count = builder.CreateBuffer(storage, sizeof(uint32_t));
    translucent.requested_count->SetName("Translucent Requested Count");
    translucent.draw_count = builder.CreateBuffer(storage, sizeof(uint32_t));
    translucent.draw_count->SetName("Translucent Draw Count");
    translucent.readback = builder.CreateBuffer(storage, sizeof(TranslucentPrimitiveReadback));
    translucent.readback->SetName("Translucent Readback Source");
    translucent.draw_command = builder.CreateBuffer(storage | RHIBufferUsageFlagBits::kIndirect,
        sizeof(RHIDrawIndirectCommand));
    translucent.draw_command->SetName("Translucent Draw Command");
    Helpers::Clear(builder, translucent.requested_count.Raw());
    Helpers::Clear(builder, translucent.draw_count.Raw());
    Helpers::Clear(builder, translucent.readback.Raw());
    Helpers::Clear(builder, view->g_buffer_->T_under_.Raw());
    Helpers::Clear(builder, view->g_buffer_->T_front_.Raw());
}

void Renderer::Render_SortAndDrawTranslucent(RendererView * view, RenderGraphBuilder & builder) {
    if (!view->translucent_ || !view->translucent_->primitives) return;
    RDGSectionGuard section(builder, "Render_SortAndDrawTranslucent");
    auto & translucent = *view->translucent_;
    const uint32_t capacity = translucent.primitive_capacity;
    auto capacity_ub = builder.Allocate<TranslucentPrimitiveCapacityUB>();
    capacity_ub->Capacity = capacity;

    auto & lib = RDGShaderLibrary::Get();
    auto finalize_shader = lib.GetShader<FinalizeTranslucentPrimitivesShader>();
    auto finalize_params = builder.Allocate<FinalizeTranslucentPrimitivesShader::Params>();
    finalize_params->CapacityUB = capacity_ub;
    finalize_params->RequestedCount = translucent.requested_count.Raw();
    finalize_params->RWDrawCount = translucent.draw_count.Raw();
    finalize_params->RWReadback = translucent.readback.Raw();
    finalize_params->RWDrawCommand = translucent.draw_command.Raw();
    Helpers::AddComputePass(builder, finalize_shader, finalize_params)->SetName("Finalize Translucent Primitives");

    auto readback_buffer = translucent.PrepareReadback(RHI::Get().GetFrameIndex());
    Helpers::ReadbackWithRDG(builder, translucent.readback.Raw(), 0,
        RHIBufferSpan {readback_buffer.Raw(), 0, sizeof(TranslucentPrimitiveReadback)});

    // Establish a deterministic order before depth sorting. Radix stability
    // then preserves this order for equal depths, independently of append atomics.
    DeviceRadixSort::AddRadixSort32BitsPass(builder, capacity,
        translucent.keys_a.Raw(), translucent.keys_c.Raw(),
        translucent.values_a.Raw(), translucent.values_b.Raw(),
        translucent.draw_count.Raw(), "Translucent Ordinal");

    auto gather_shader = lib.GetShader<GatherTranslucentDepthKeysShader>();
    auto gather_params = builder.Allocate<GatherTranslucentDepthKeysShader::Params>();
    gather_params->RWDrawCount = translucent.draw_count.Raw();
    gather_params->OrdinalSortedIndices = translucent.values_b.Raw();
    gather_params->DepthKeys = translucent.keys_b.Raw();
    gather_params->RWOrderedDepthKeys = translucent.keys_a.Raw();
    auto gather_command = Helpers::SpawnDispatchIndirectCommand1D(
        builder, translucent.draw_count.Raw(), capacity, 64);
    Helpers::AddComputeIndirectPass(builder, gather_shader, gather_params, gather_command.Raw())
        ->SetName("Gather Translucent Depth Keys");

    DeviceRadixSort::AddRadixSort32BitsPass(builder, capacity,
        translucent.keys_a.Raw(), translucent.keys_b.Raw(),
        translucent.values_b.Raw(), translucent.values_a.Raw(),
        translucent.draw_count.Raw(), "Translucent Depth");

    auto draw_shader = lib.GetShader<DrawTranslucentShader>();
    auto draw_params = builder.Allocate<DrawTranslucentShader::Params>();
    draw_params->View = view->view_common_params_;
    draw_params->Primitives = translucent.primitives.Raw();
    draw_params->SortedIndirection = translucent.values_a.Raw();
    draw_params->LiquidDepth = view->g_buffer_->L_depth_.Raw();
    draw_params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;
    draw_params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
    draw_params->Under = view->g_buffer_->T_under_.Raw();
    draw_params->Under.load_op = RHILoadOpType::kLoad;
    draw_params->Front = view->g_buffer_->T_front_.Raw();
    draw_params->Front.load_op = RHILoadOpType::kLoad;
    draw_params->Depth = view->g_buffer_->G_depth_.Raw();
    draw_params->Depth.load_op = RHILoadOpType::kLoad;
    auto pass = builder.AddPass<DrawTranslucentShader>({}, draw_shader, draw_params,
        [draw_shader, draw_params, command = translucent.draw_command.Raw()](
            RDGPass * rdg_pass, RHICommandQueueGraphics & queue) {
            RDGCommandHelper::BeginGraphicsRender(queue, draw_shader, rdg_pass->GetParameterTableId(),
                &DrawTranslucentShader::GetShaderParamStructInfo()->render_pass_info_, draw_params);
            queue.SetCullMode(RHICullModeType::kNone);
            queue.DrawIndirect(command->GetRHI());
            RDGCommandHelper::EndGraphicsRender(queue);
        });
    pass->AddBufferH(translucent.draw_command.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead,
        RHIPipelineStageFlagBits::kIndirect);
    pass->SetName("Draw Translucent Primitives");
}

MI_NAMESPACE_END
