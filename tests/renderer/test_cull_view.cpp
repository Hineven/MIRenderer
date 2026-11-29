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
#include <renderer/mi_renderer_view.h>
#include <renderer/mi_sun_shadow.h>
#include "renderer/r_persistent.h"

MI_NAMESPACE_BEGIN

namespace {

glm::dmat4 ReverseDepth(glm::dmat4 projection) {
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
    const auto projection = glm::perspectiveRH_ZO(state.camera.fov_Y, 16.0 / 9.0,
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
    const auto projection = glm::orthoRH_ZO(-64.0, 64.0, -64.0, 64.0,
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
    main_view.BeginRaster(MakePerspectiveState());
    light_view.BeginRaster(MakeLightState());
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

TEST(CullViewSmoke, BatchOrderFollowsConfigurationChanges) {
    DrawRegistry registry;
    DrawBatchDesc back_desc {};
    back_desc.source_type = DrawSourceType::kStaticMesh;
    back_desc.pass_family = DrawPassFlagBits::kMainRaster;
    back_desc.pipeline_key = 0;
    back_desc.cull_mode = RHICullModeType::kBack;
    back_desc.binding_stride = sizeof(uint32_t) * 2;
    DrawBatchDesc forward_desc = back_desc;
    forward_desc.pipeline_key = 1;
    forward_desc.cull_mode = RHICullModeType::kNone;
    DrawBatchDesc shadow_desc = back_desc;
    shadow_desc.pass_family = DrawPassFlagBits::kShadowDepth;
    DrawBatchDesc two_sided_desc = back_desc;
    two_sided_desc.cull_mode = RHICullModeType::kNone;

    const DrawBatchId back = registry.AddBatch(back_desc);
    const DrawBatchId forward = registry.AddBatch(forward_desc);
    const DrawBatchId shadow = registry.AddBatch(shadow_desc);
    const DrawBatchId two_sided = registry.AddBatch(two_sided_desc);
    auto expected = std::vector<DrawBatchId> {two_sided, back, forward, shadow};
    const auto ordered = registry.GetOrderedBatchIds();
    EXPECT_EQ(std::vector<DrawBatchId>(ordered.begin(), ordered.end()), expected);

    back_desc.cull_mode = RHICullModeType::kNone;
    ASSERT_TRUE(registry.UpdateBatchResources(back, back_desc));
    expected = {back, two_sided, forward, shadow};
    const auto reordered = registry.GetOrderedBatchIds();
    EXPECT_EQ(std::vector<DrawBatchId>(reordered.begin(), reordered.end()), expected);

    ASSERT_TRUE(registry.RemoveBatch(two_sided));
    expected = {back, forward, shadow};
    const auto remaining = registry.GetOrderedBatchIds();
    EXPECT_EQ(std::vector<DrawBatchId>(remaining.begin(), remaining.end()), expected);
    registry.Clear();
    EXPECT_TRUE(registry.GetOrderedBatchIds().empty());
}

TEST(CullViewSmoke, CameraHistoryKeepsDoublePrecision) {
    RendererView view;
    ViewCommonShaderParameters gpu_parameters {};
    view.view_common_params_ = &gpu_parameters;
    view.camera_.position = glm::dvec3(124203.10774575347, 2159.646630709941, -55942.686776573486);
    view.camera_jitter_ = glm::dvec2(1.0 / 1921.0, -1.0 / 1081.0);
    view.unjittered_world_to_ndc_ = glm::translate(glm::dmat4(1.0), view.camera_.position);

    RendererViewPersistentData history;
    history.FinalUpdate(&view);
    EXPECT_DOUBLE_EQ(history.prev_camera.position.x, view.camera_.position.x);
    EXPECT_DOUBLE_EQ(history.prev_camera.position.y, view.camera_.position.y);
    EXPECT_DOUBLE_EQ(history.prev_camera.position.z, view.camera_.position.z);
    EXPECT_EQ(history.prev_unjittered_world_to_ndc_, view.unjittered_world_to_ndc_);
    EXPECT_EQ(history.prev_camera_jitter_, view.camera_jitter_);
    EXPECT_TRUE(history.prev_unjittered_world_to_ndc_valid_);
}

TEST(CullViewSmoke, OrthographicHistoryHasIndependentLifetime) {
    CullView main_view;
    CullView light_view(CullViewKind::kOrthographic);
    auto main_state = MakePerspectiveState();
    auto light_state = MakeLightState();
    main_state.frame_index = 10;
    light_state.frame_index = 10;
    main_view.BeginRaster(main_state);
    light_view.BeginRaster(light_state);
    auto main_textures = MakeHistoryTextures(main_state.hiz_dimensions);
    auto light_textures = MakeHistoryTextures(light_state.hiz_dimensions);
    ASSERT_TRUE(main_view.CaptureHistory(main_textures[0], main_textures[1], main_textures[2]));
    ASSERT_TRUE(light_view.CaptureHistory(light_textures[0], light_textures[1], light_textures[2]));

    main_state.frame_index = 11;
    light_state.frame_index = 11;
    main_view.BeginRaster(main_state);
    light_view.BeginRaster(light_state);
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
    light_view.BeginRaster(light_state);
    EXPECT_EQ(light_view.CheckHistory(light_view.GetCurrentState()),
        CullHistoryInvalidationReason::kViewportChanged);
    ASSERT_TRUE(light_view.CaptureHistory(light_textures[0], light_textures[1], light_textures[2]));
    light_state.frame_index = 13;
    light_view.BeginRaster(light_state);
    EXPECT_TRUE(light_view.CanUseHistory());
}

TEST(CullViewSmoke, HistoryAgeCountsOnlyViewRasters) {
    CullView light_view(CullViewKind::kOrthographic);
    auto light_state = MakeLightState();
    light_state.frame_index = 10;
    light_view.BeginRaster(light_state);
    auto textures = MakeHistoryTextures(light_state.hiz_dimensions);
    ASSERT_TRUE(light_view.CaptureHistory(textures[0], textures[1], textures[2]));
    EXPECT_EQ(light_view.GetCurrentState().raster_serial, 1);

    // Global frame jumps do not age this view's history. Only BeginRaster advances it.
    light_state.frame_index = 100000;
    light_view.BeginRaster(light_state);
    EXPECT_EQ(light_view.GetCurrentState().raster_serial, 2);
    EXPECT_TRUE(light_view.CanUseHistory());

    // The previous raster did not capture new history, so the next raster has age two.
    light_state.frame_index = 200000;
    light_view.BeginRaster(light_state);
    EXPECT_EQ(light_view.GetCurrentState().raster_serial, 3);
    EXPECT_TRUE(light_view.CanUseHistory());

    light_state.frame_index = 300000;
    light_view.BeginRaster(light_state);
    EXPECT_EQ(light_view.GetCurrentState().raster_serial, 4);
    EXPECT_EQ(light_view.CheckHistory(light_view.GetCurrentState()),
        CullHistoryInvalidationReason::kTooOld);
}

TEST(DrawRegistryTransformSmoke, PublishesDirtyRowsAndAdvancesHistory) {
    DrawRegistry registry;
    Transform transform {};
    transform.position = {1024.25, -2048.5, 4096.75};
    DrawItemDesc desc {};
    desc.source_type = DrawSourceType::kGigaVoxelExactChunk;
    desc.source_header_id = 7;
    desc.base_transform = WorldBaseTransform::FromTransform(transform);
    const auto id = registry.AddItem(desc);
    ASSERT_NE(id, kInvalidDrawItemId);
    EXPECT_EQ(registry.GetDirtyGigaVoxelTransformRows().size(), 1);
    EXPECT_EQ(registry.GetDirtyPrevGigaVoxelTransformRows().size(), 1);
    registry.ConsumeGigaVoxelTransformUploads();

    registry.AdvanceFrame();
    EXPECT_TRUE(registry.GetDirtyGigaVoxelTransformRows().empty());
    EXPECT_TRUE(registry.GetDirtyPrevGigaVoxelTransformRows().empty());
    // An unchanged world transform, including a render-only re-snap, has no row work.
    registry.UpdateItem(id, desc);
    EXPECT_TRUE(registry.GetDirtyGigaVoxelTransformRows().empty());

    const auto initial = desc.base_transform;
    transform.position.x += 3.5;
    desc.base_transform = WorldBaseTransform::FromTransform(transform);
    registry.UpdateItem(id, desc);
    EXPECT_EQ(registry.GetDirtyGigaVoxelTransformRows().size(), 1);
    EXPECT_TRUE(registry.GetDirtyPrevGigaVoxelTransformRows().empty());
    EXPECT_EQ(registry.GetPrevGigaVoxelTransforms()[id], initial);
    registry.ConsumeGigaVoxelTransformUploads();

    registry.AdvanceFrame();
    EXPECT_EQ(registry.GetDirtyPrevGigaVoxelTransformRows().size(), 1);
    EXPECT_EQ(registry.GetPrevGigaVoxelTransforms()[id], desc.base_transform);
    registry.ConsumeGigaVoxelTransformUploads();
    registry.AdvanceFrame();
    EXPECT_TRUE(registry.GetDirtyPrevGigaVoxelTransformRows().empty());
}

TEST(SunShadowSmoke, OwnsSingleDepthArray) {
    SunShadowClipmap clipmap;
    clipmap.CreateResources();
    auto * depth = clipmap.GetDepthArray();
    ASSERT_NE(depth, nullptr);
    const auto desc = depth->GetDesc();
    EXPECT_EQ(desc.type, RHITextureType::k2DArray);
    EXPECT_EQ(desc.dimensions.width, kSunShadowResolution);
    EXPECT_EQ(desc.dimensions.height, kSunShadowResolution);
    EXPECT_EQ(desc.array_layers, kSunShadowLevelCount);
    EXPECT_EQ(desc.mip_levels, 1);
    EXPECT_EQ(desc.format, PixelFormatType::kD32_FLOAT);
    EXPECT_TRUE((desc.usage & RHITextureUsageFlagBits::kDepthStencil).flags != 0);
    EXPECT_TRUE((desc.usage & RHITextureUsageFlagBits::kShaderResource).flags != 0);
    EXPECT_FLOAT_EQ(SunShadowClipmap::GetLevelExtentMeters(0), 128.0f);
    EXPECT_FLOAT_EQ(SunShadowClipmap::GetLevelExtentMeters(10), 131072.0f);

    clipmap.CreateResources();
    EXPECT_EQ(clipmap.GetDepthArray(), depth);
}

TEST(SunShadowSmoke, InitializesOneLevelAtATime) {
    SunShadowClipmap clipmap;
    auto main_view = MakePerspectiveState();
    main_view.frame_index = 0;
    const AABB caster_bounds = AABB::FromCenterAndHalfSize({}, glm::vec3(256.0f));
    for (uint32_t expected_level = 0; expected_level < kSunShadowLevelCount; ++expected_level) {
        ASSERT_EQ(clipmap.SelectLevelToRaster(main_view.frame_index), expected_level);
        const auto raster = clipmap.BuildLevelRasterState(
            expected_level, main_view, {0.0f, -1.0f, 0.0f}, caster_bounds);
        clipmap.BeginLevelRaster(expected_level, raster);
        clipmap.CommitLevelRaster(expected_level, raster, 7, 11);
        EXPECT_TRUE(clipmap.GetLevels()[expected_level].ready);
        EXPECT_EQ(clipmap.GetLevels()[expected_level].update_serial, 1);
        EXPECT_EQ(clipmap.IsReady(), expected_level == kSunShadowLevelCount - 1);
        ++main_view.frame_index;
    }
    EXPECT_EQ(clipmap.SelectLevelToRaster(main_view.frame_index), kInvalidSunShadowLevel);
}

TEST(SunShadowSmoke, FailedUpdateKeepsPublishedVersion) {
    SunShadowClipmap clipmap;
    auto main_view = MakePerspectiveState();
    main_view.frame_index = 4;
    const AABB caster_bounds = AABB::FromCenterAndHalfSize({}, glm::vec3(256.0f));
    const auto initial = clipmap.BuildLevelRasterState(
        0, main_view, {0.0f, -1.0f, 0.0f}, caster_bounds);
    clipmap.BeginLevelRaster(0, initial);
    clipmap.CommitLevelRaster(0, initial, 7, 11);
    const auto published_matrix = clipmap.GetLevels()[0].capture_world_to_ndc_reversed_z;

    main_view.camera.position.x += 100.0f;
    main_view.frame_index = 5;
    const auto replacement = clipmap.BuildLevelRasterState(
        0, main_view, {0.0f, -1.0f, 0.0f}, caster_bounds);
    ASSERT_TRUE(clipmap.NeedsLevelRaster(0, replacement, 7, 11));
    clipmap.BeginLevelRaster(0, replacement);
    clipmap.CancelLevelRaster(0);
    const auto & level = clipmap.GetLevels()[0];
    EXPECT_TRUE(level.ready);
    EXPECT_TRUE(level.dirty);
    EXPECT_TRUE(level.failed);
    EXPECT_EQ(level.update_serial, 1);
    EXPECT_EQ(level.capture_world_to_ndc_reversed_z, published_matrix);
}

} // namespace mi

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
