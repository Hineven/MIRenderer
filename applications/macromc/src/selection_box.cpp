/*
 * Created: 2026/12/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "selection_box.h"

#include <algorithm>
#include <cmath>

#include "core/pixel_format.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_cmd.h"
#include "rdg/rdg_shader.h"
#include "rhi/rhi_types.h"

// The view constants, shared between the shaders and C++.
#include "shaders/shared/SharedView.hlsl"

using namespace mi;

MACROMC_NAMESPACE_BEGIN

namespace {

// The lines lie this far outside the block, so that they pass the depth test
// over the faces they run along.
constexpr double kOutlineInflate = 0.002;
// Linear RGB, and the alpha at the centre of a band.
constexpr glm::vec4 kOutlineColor(0.0f, 0.0f, 0.0f, 0.4f);
// The width of a band when the short side of the target is 1080 pixels.
constexpr float kOutlineWidthPixels = 2.0f;
// Six vertices per edge, twelve edges.
constexpr int kVertexCount = 72;

class SelectionBoxShader : public RDGShader {
public:
    // Same layout as SelectionBoxUB in the shader.
    struct SelectionBoxUB {
        // Render space
        glm::vec3 BoxMin;
        float Padding0;
        glm::vec3 BoxMax;
        float Padding1;
        // Linear RGB and alpha
        glm::vec4 Color;
        // Of the color target, in pixels
        glm::uvec2 OutputDimensions;
        float HalfWidthPixels;
        float Padding2;
    };

    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(SelectionBoxUB, UB)
        SHADER_RENDER_TARGET(
            PixelFormatType::kR8G8B8A8_UNORM, Color,
            RDGShaderRenderTargetBlendingSettings{
                RHIBlendOpType::kBlendAdd,
                RHIBlendFactorType::kSrcAlpha,
                RHIBlendFactorType::kOneMinusSrcAlpha})
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig () {
        RDGShaderPipelineConfig config {};
        // The outline is tested against the scene depth and leaves it as it is.
        // Reversed-Z.
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        config.depth_write_enabled = false;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(
    SelectionBoxShader, "applications/macromc/shaders/SelectionBox.hlsl",
    "SelectionBoxVS", "SelectionBoxPS");

} // namespace

void DrawSelectionBoxPass (mi::RendererView & view, mi::RenderGraphBuilder & builder,
                           const mi::RendererViewForwardStage & stage, const glm::ivec3 & block) {
    const auto & dimensions = stage.color->GetDesc().dimensions;
    const float short_side = static_cast<float>(std::min(dimensions.width, dimensions.height));

    auto params = builder.Allocate<SelectionBoxShader::Parameters>();
    params->View = view.view_common_params_;
    params->UB = builder.Allocate<SelectionBoxShader::SelectionBoxUB>();
    // The camera is close: the subtraction is exact in double.
    params->UB->BoxMin = glm::vec3(glm::dvec3(block) - kOutlineInflate - view.render_origin_);
    params->UB->BoxMax = glm::vec3(glm::dvec3(block) + 1.0 + kOutlineInflate - view.render_origin_);
    params->UB->Color = kOutlineColor;
    params->UB->OutputDimensions = glm::uvec2(dimensions.width, dimensions.height);
    params->UB->HalfWidthPixels =
        0.5f * std::max(1.0f, std::round(kOutlineWidthPixels * short_side / 1080.0f));
    // Over what the earlier passes of the stage left in the color.
    params->Color = stage.color;
    params->Color.load_op = RHILoadOpType::kLoad;
    params->Depth = stage.depth;

    auto shader = RDGShaderLibrary::Get().GetShader<SelectionBoxShader>();
    builder.AddPass<SelectionBoxShader>({}, shader, params,
        [shader, params](RDGPass * pass, RHICommandQueueGraphics & queue) {
            RDGCommandHelper::Draw(queue, shader, pass->GetParameterTableId(),
                &SelectionBoxShader::GetShaderParamStructInfo()->render_pass_info_, params, kVertexCount);
        });
}

MACROMC_NAMESPACE_END
