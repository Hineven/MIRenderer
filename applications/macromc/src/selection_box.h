/*
 * Created: 2026/12/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_SELECTION_BOX_H
#define MACROMC_SELECTION_BOX_H

#include <glm/glm.hpp>

#include "macromc/macromc.h"
#include "renderer/mi_renderer_view.h"

MACROMC_NAMESPACE_BEGIN

// Outline of the selected block, drawn as a pass of the forward stage of a
// view (RendererView::AddForwardPass).
//
// The outline is the twelve edges of the block, each a band of a width in
// pixels. It is tested against the scene depth, so terrain in front of the
// block hides it. The stage is after TAA: the bands are not accumulated.

// Records the outline of the world block position `block` into the graph.
// Called on the render thread, from a pass of the forward stage.
void DrawSelectionBoxPass (mi::RendererView & view, mi::RenderGraphBuilder & builder,
                           const mi::RendererViewForwardStage & stage, const glm::ivec3 & block);

MACROMC_NAMESPACE_END

#endif // MACROMC_SELECTION_BOX_H
