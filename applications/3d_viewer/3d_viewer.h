/*
 * Created: 2025/4/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef INC_3D_VIEWER_H
#define INC_3D_VIEWER_H

#include <rdg/rdg_pool.h>

#include "rdg/rdg_builder.h"
#include "renderer/mi_renderer_export.h"

namespace MI_NAMESPACE {
    struct RendererView;
}

MI_NAMESPACE::TRef<MI_NAMESPACE::RendererExports> RenderFrame (
    MI_NAMESPACE::RenderGraphBuilder & builder,
    MI_NAMESPACE::RendererView * view_state,
    bool render_scene,
    MI_NAMESPACE::TRef<MI_NAMESPACE::RDGTexture> & suspended_scene_color
);

#endif //INC_3D_VIEWER_H
