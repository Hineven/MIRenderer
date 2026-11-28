/*
 * Created: 2026/11/28
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <array>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

#include <rdg/rdg_resource.h>
#include <renderer/mi_cull_view.h>
#include <renderer/mi_draw_registry.h>

MI_NAMESPACE_BEGIN

namespace {

glm::mat4 ReverseDepth(glm::mat4 projection) {
    for (uint32_t column = 0; column < 4; ++column) {
        projection[column][2] = projection[column][3] - projection[column][2];
    }
    return projection;
}

CullViewState MakePerspectiveState() {
    CullViewState state {};
    state.kind = CullViewKind::kPerspective;
    state.camera.position = {0.0f, 0.0f, 10.0f};
    state.camera.direction = {0.0f, 0.0f, -1.0f};
    state.camera.up = {0.0f, 1.0f, 0.0f};
    state.camera.fov_Y = glm::radians(60.0f);
    state.camera.near_plane = 0.1f;
    state.camera.far_plane = 200.0f;
    state.world_to_view = glm::lookAt(state.camera.position,
        state.camera.position + state.camera.direction, state.camera.up);
    const auto projection = glm::perspectiveRH_ZO(state.camera.fov_Y, 16.0f / 9.0f,
        state.camera.near_plane, state.camera.far_plane);
    state.world_to_ndc_reversed_z = ReverseDepth(projection) * state.world_to_view;
    state.viewport_dimensions = {1280, 720};
    state.hiz_dimensions = {64, 36};
    return state;
}

CullViewState MakeLightState() {
    CullViewState state {};
    state.kind = CullViewKind::kOrthographic;
    state.camera.position = {0.0f, 128.0f, 0.0f};
    state.camera.direction = {0.0f, -1.0f, 0.0f};
    state.camera.up = {0.0f, 0.0f, -1.0f};
    state.camera.near_plane = 0.1f;
    state.camera.far_plane = 256.0f;
    state.world_to_view = glm::lookAt(state.camera.position,
        state.camera.position + state.camera.direction, state.camera.up);
    const auto projection = glm::orthoRH_ZO(-64.0f, 64.0f, -64.0f, 64.0f,
        state.camera.near_plane, state.camera.far_plane);
    state.world_to_ndc_reversed_z = ReverseDepth(projection) * state.world_to_view;
    state.viewport_dimensions = {2048, 2048};
    state.hiz_dimensions = {64, 64};
    return state;
}

std::array<TRef<RDGTexture>, 3> MakeHistoryTextures(glm::uvec2 dimensions) {
    return {
        RDGTexture::Create2D(dimensions.x, dimensions.y, PixelFormatType::kR32_FLOAT),
        RDGTexture::Create2D(dimensions.x, dimensions.y, PixelFormatType::kR32_FLOAT),
        RDGTexture::Create2D(dimensions.x, dimensions.y, PixelFormatType::kR32_UINT),
    };
}

} // namespace

TEST(CullViewSmoke, SharedRegistryHasIndependentOrthographicOutput) {
    DrawRegistry registry;
    DrawBatchDesc main_batch_desc {};
    main_batch_desc.pass_family = DrawPassFlagBits::kMainRaster;
    DrawBatchDesc shadow_batch_desc {};
    shadow_batch_desc.pass_family = DrawPassFlagBits::kShadowDepth;
    const auto main_batch = registry.AddBatch(main_batch_desc);
    const auto shadow_batch = registry.AddBatch(shadow_batch_desc);
    ASSERT_NE(main_batch, kInvalidDrawBatchId);
    ASSERT_NE(shadow_batch, kInvalidDrawBatchId);

    const std::array<AABB, 3> bounds = {
        AABB::FromCenterAndHalfSize({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}),
        AABB::FromCenterAndHalfSize({0.0f, 0.0f, -100.0f}, {1.0f, 1.0f, 1.0f}),
        AABB::FromCenterAndHalfSize({30.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}),
    };
    for (const auto & item_bounds : bounds) {
        DrawItemDesc item_desc {};
        item_desc.world_bounds = item_bounds;
        item_desc.candidate_pass_mask = DrawPassFlagBits::kMainRaster | DrawPassFlagBits::kShadowDepth;
        const auto item = registry.AddItem(item_desc);
        ASSERT_NE(item, kInvalidDrawItemId);
        const auto main_variant = registry.AddVariant(item, DrawPassFlagBits::kMainRaster);
        const auto shadow_variant = registry.AddVariant(item, DrawPassFlagBits::kShadowDepth);
        ASSERT_NE(main_variant, kInvalidDrawVariantId);
        ASSERT_NE(shadow_variant, kInvalidDrawVariantId);
        RHIDrawIndexedIndirectCommand command {};
        command.index_count = 3;
        command.instance_count = 1;
        EXPECT_NE(registry.AddRange(main_variant, main_batch, command, item_bounds), kInvalidDrawRangeId);
        EXPECT_NE(registry.AddRange(shadow_variant, shadow_batch, command, item_bounds), kInvalidDrawRangeId);
    }

    CullView main_view;
    CullView light_view(CullViewKind::kOrthographic);
    main_view.BeginFrame(MakePerspectiveState());
    light_view.BeginFrame(MakeLightState());
    VisibleSet main_visible;
    VisibleSet light_visible;
    CullDrawItemsCPU(registry, main_view, DrawPassFlagBits::kMainRaster, main_visible);
    CullDrawItemsCPU(registry, light_view, DrawPassFlagBits::kShadowDepth, light_visible);

    EXPECT_EQ(main_visible.visible_items, std::vector<DrawItemId>({0, 1}));
    EXPECT_EQ(light_visible.visible_items, std::vector<DrawItemId>({0, 2}));
    EXPECT_EQ(main_visible.visible_ranges, std::vector<DrawRangeId>({0, 2}));
    EXPECT_EQ(light_visible.visible_ranges, std::vector<DrawRangeId>({1, 5}));

    ASSERT_TRUE(registry.SetItemActive(2, false));
    VisibleSet updated_light_visible;
    CullDrawItemsCPU(registry, light_view, DrawPassFlagBits::kShadowDepth, updated_light_visible);
    EXPECT_EQ(updated_light_visible.visible_items, std::vector<DrawItemId>({0}));
    EXPECT_EQ(main_visible.visible_items, std::vector<DrawItemId>({0, 1}));
}

TEST(CullViewSmoke, OrthographicHistoryHasIndependentLifetime) {
    CullView main_view;
    CullView light_view(CullViewKind::kOrthographic);
    auto main_state = MakePerspectiveState();
    auto light_state = MakeLightState();
    main_state.frame_index = 10;
    light_state.frame_index = 10;
    main_view.BeginFrame(main_state);
    light_view.BeginFrame(light_state);
    auto main_textures = MakeHistoryTextures(main_state.hiz_dimensions);
    auto light_textures = MakeHistoryTextures(light_state.hiz_dimensions);
    ASSERT_TRUE(main_view.CaptureHistory(main_textures[0], main_textures[1], main_textures[2]));
    ASSERT_TRUE(light_view.CaptureHistory(light_textures[0], light_textures[1], light_textures[2]));

    main_state.frame_index = 11;
    light_state.frame_index = 11;
    main_view.BeginFrame(main_state);
    light_view.BeginFrame(light_state);
    ASSERT_TRUE(main_view.CanUseHistory());
    ASSERT_TRUE(light_view.CanUseHistory());
    main_view.InvalidateHistory();
    EXPECT_FALSE(main_view.CanUseHistory());
    EXPECT_TRUE(light_view.CanUseHistory());
    EXPECT_EQ(light_view.GetHistory().far_hiz_texture.Raw(), light_textures[1].Raw());

    main_view.ClearHistory();
    EXPECT_TRUE(light_view.CanUseHistory());
    EXPECT_EQ(light_view.GetHistory().hiz_texture.Raw(), light_textures[0].Raw());

    light_state.frame_index = 12;
    light_state.viewport_dimensions = {1024, 1024};
    light_view.BeginFrame(light_state);
    EXPECT_EQ(light_view.CheckHistory(light_view.GetCurrentState()),
        CullHistoryInvalidationReason::kViewportChanged);
    ASSERT_TRUE(light_view.CaptureHistory(light_textures[0], light_textures[1], light_textures[2]));
    light_state.frame_index = 13;
    light_view.BeginFrame(light_state);
    EXPECT_TRUE(light_view.CanUseHistory());
}

} // namespace mi

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
