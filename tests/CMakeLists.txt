# Add Google Test
find_package(GTest REQUIRED)
include_directories(${GTEST_INCLUDE_DIRS})

# Enable testing
enable_testing()

# Example
add_executable(example_test test_example.cpp)
target_link_libraries(example_test ${GTEST_LIBRARIES})
add_test(NAME example COMMAND example_test)

# Core - Task System Test
add_executable(core_task_test core/test_task_system.cpp)
target_link_libraries(core_task_test core infra ${GTEST_LIBRARIES})
mi_apply_app_manifest(core_task_test)
add_test(NAME core_task COMMAND core_task_test)

# Core - Command Line Test
add_executable(core_command_line_test core/test_command_line.cpp)
target_link_libraries(core_command_line_test core infra ${GTEST_LIBRARIES})
mi_apply_app_manifest(core_command_line_test)
add_test(NAME core_command_line COMMAND core_command_line_test)

# Core - SizeClassAllocator Test
add_executable(core_size_class_allocator_test core/test_size_class_allocator.cpp)
target_link_libraries(core_size_class_allocator_test core ${GTEST_LIBRARIES})
mi_apply_app_manifest(core_size_class_allocator_test)
add_test(NAME core_size_class_allocator COMMAND core_size_class_allocator_test)

# Infra
add_executable(infra_test infra/infra_test.cpp)
target_link_libraries(infra_test infra core ${GTEST_LIBRARIES})
mi_apply_app_manifest(infra_test)
add_test(NAME infra COMMAND infra_test)

# RHI
find_package(Stb REQUIRED)
find_package(cpptrace CONFIG REQUIRED)
add_executable(rhi_test rhi/rhi_test.cpp rhi/rhi_test_bindless.cpp rhi/rhi_test_rt.cpp)
file(GLOB RHI_TEST_RESOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/rhi/resources/*")
set(RHI_DEST_DIR ${CMAKE_CURRENT_BINARY_DIR}/rhi/resources)
add_custom_target(
        copy_rhi_resources ALL
        # 1. 先创建目录
        COMMAND ${CMAKE_COMMAND} -E make_directory ${RHI_DEST_DIR}
        # 2. 再复制文件
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${RHI_TEST_RESOURCE_FILES}
        ${RHI_DEST_DIR}
        DEPENDS ${RHI_TEST_RESOURCE_FILES}
        COMMENT "Copying RHI resources to build directory"
)
add_dependencies(
        rhi_test
        copy_rhi_resources
)
# Make sure the destination directory exists
add_custom_command(
        TARGET copy_rhi_resources
        PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
        ${CMAKE_CURRENT_BINARY_DIR}/rhi/resources/
)
target_include_directories(rhi_test PRIVATE ${Stb_INCLUDE_DIR})
target_link_libraries(rhi_test PRIVATE cpptrace::cpptrace infra rhi core ${GTEST_LIBRARIES})
mi_apply_app_manifest(rhi_test)
if(WIN32 AND MI_ENABLE_AFTERMATH AND DEFINED MI_AFTERMATH_DLL)
    add_custom_command(TARGET rhi_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MI_AFTERMATH_DLL}" $<TARGET_FILE_DIR:rhi_test>
        COMMENT "Copying GFSDK_Aftermath_Lib.x64.dll to test output directory"
    )
endif()
add_test(NAME rhi COMMAND rhi_test)

add_executable(renderer_async_streamer_test renderer/test_async_streamer.cpp)
target_link_libraries(renderer_async_streamer_test PRIVATE renderer infra core ${GTEST_LIBRARIES})
mi_apply_app_manifest(renderer_async_streamer_test)
if(WIN32 AND MI_ENABLE_AFTERMATH AND DEFINED MI_AFTERMATH_DLL)
    add_custom_command(TARGET renderer_async_streamer_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MI_AFTERMATH_DLL}" $<TARGET_FILE_DIR:renderer_async_streamer_test>
        COMMENT "Copying GFSDK_Aftermath_Lib.x64.dll to test output directory"
    )
endif()
add_test(NAME renderer_async_streamer COMMAND renderer_async_streamer_test)

# Renderer - persistent cull views (CPU-only smoke)
add_executable(renderer_cull_view_test renderer/test_cull_view.cpp)
target_link_libraries(renderer_cull_view_test PRIVATE renderer rdg infra core ${GTEST_LIBRARIES})
mi_apply_app_manifest(renderer_cull_view_test)
add_test(NAME renderer_cull_view COMMAND renderer_cull_view_test)

# Renderer - GigaVoxel streaming (headless GPU: cold bring-in, TFC eviction /
# host restoration, replacement, stale pending, remove-in-flight; dedicated
# transfer queue and forced fallback variants inside the binary)
add_executable(renderer_giga_voxel_streaming_test renderer/test_giga_voxel_streaming.cpp)
target_link_libraries(renderer_giga_voxel_streaming_test PRIVATE renderer infra core ${GTEST_LIBRARIES})
mi_apply_app_manifest(renderer_giga_voxel_streaming_test)
if(WIN32 AND MI_ENABLE_AFTERMATH AND DEFINED MI_AFTERMATH_DLL)
    add_custom_command(TARGET renderer_giga_voxel_streaming_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MI_AFTERMATH_DLL}" $<TARGET_FILE_DIR:renderer_giga_voxel_streaming_test>
        COMMENT "Copying GFSDK_Aftermath_Lib.x64.dll to test output directory"
    )
endif()
add_test(NAME renderer_giga_voxel_streaming COMMAND renderer_giga_voxel_streaming_test)

# RDG
add_executable(rdg_test rdg/rdg_test.cpp)
# Create custom commands to copy the shader file at build time
file(GLOB RDG_TEST_SHADER_FILES "${CMAKE_CURRENT_SOURCE_DIR}/rdg/resources/*.hlsl")
set(RDG_DEST_DIR ${CMAKE_CURRENT_BINARY_DIR}/rdg/resources)
add_custom_target(
        copy_rdg_resources ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory ${RDG_DEST_DIR}
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${RDG_TEST_SHADER_FILES}
        ${RDG_DEST_DIR}
        DEPENDS ${RDG_TEST_SHADER_FILES}
        COMMENT "Copying RDG resources to build directory"
)
add_dependencies(
        rdg_test
        copy_rdg_resources
)

# Make sure the destination directory exists
add_custom_command(
        TARGET copy_rdg_resources
        PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
        ${CMAKE_CURRENT_BINARY_DIR}/rdg/resources/
)
# Add resource file to the test target
target_sources(rdg_test PRIVATE ${RDG_TEST_SHADER_FILES})
target_include_directories(rdg_test PRIVATE ${Stb_INCLUDE_DIR})
target_link_libraries(rdg_test PRIVATE cpptrace::cpptrace infra rhi rdg core ${GTEST_LIBRARIES})
mi_apply_app_manifest(rdg_test)
add_test(NAME rdg COMMAND rdg_test)

# Util
add_executable(util_test util/util_test.cpp util/test_fixed_allocator.cpp)
target_link_libraries(util_test PRIVATE cpptrace::cpptrace infra rhi rdg util core ${GTEST_LIBRARIES})
mi_apply_app_manifest(util_test)
add_test(NAME util COMMAND util_test)

# Renderer - Light Cluster Hierarchy
add_executable(
        renderer_light_cluster_test
        renderer/test_light_cluster_hierarchy.cpp
        renderer/test_light_cluster_hierarchy_gltf_template.cpp
)

file(GLOB RENDERER_TEST_RESOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/renderer/resources/*.gltf"
        "${CMAKE_CURRENT_SOURCE_DIR}/renderer/resources/*.glb"
        "${CMAKE_CURRENT_SOURCE_DIR}/renderer/resources/*.bin"
        "${CMAKE_CURRENT_SOURCE_DIR}/renderer/resources/*.png"
        "${CMAKE_CURRENT_SOURCE_DIR}/renderer/resources/*.jpg"
        "${CMAKE_CURRENT_SOURCE_DIR}/renderer/resources/*.jpeg"
)
set(RENDERER_DEST_DIR ${CMAKE_CURRENT_BINARY_DIR}/renderer/resources)
if(RENDERER_TEST_RESOURCE_FILES)
    add_custom_target(
            copy_renderer_resources ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory ${RENDERER_DEST_DIR}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${RENDERER_TEST_RESOURCE_FILES}
            ${RENDERER_DEST_DIR}
            DEPENDS ${RENDERER_TEST_RESOURCE_FILES}
            COMMENT "Copying renderer test resources to build directory"
    )
else()
    add_custom_target(
            copy_renderer_resources ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory ${RENDERER_DEST_DIR}
            COMMENT "No renderer test resources found yet; created destination directory"
    )
endif()
add_dependencies(renderer_light_cluster_test copy_renderer_resources)

target_link_libraries(renderer_light_cluster_test PRIVATE renderer util ${GTEST_LIBRARIES})
mi_apply_app_manifest(renderer_light_cluster_test)
add_test(NAME renderer_light_cluster COMMAND renderer_light_cluster_test)

# Renderer - KD-Tree
add_executable(renderer_kd_tree_test renderer/test_kd_tree.cpp)
target_link_libraries(renderer_kd_tree_test PRIVATE renderer util ${GTEST_LIBRARIES})
mi_apply_app_manifest(renderer_kd_tree_test)
add_test(NAME renderer_kd_tree COMMAND renderer_kd_tree_test)

# Renderer - GigaVoxel TFC partition grouping
add_executable(renderer_giga_voxel_partition_test renderer/test_giga_voxel_partition.cpp)
target_link_libraries(renderer_giga_voxel_partition_test PRIVATE renderer util ${GTEST_LIBRARIES})
mi_apply_app_manifest(renderer_giga_voxel_partition_test)
add_test(NAME renderer_giga_voxel_partition COMMAND renderer_giga_voxel_partition_test)

add_executable(renderer_giga_voxel_coverage_test renderer/test_giga_voxel_coverage.cpp)
target_link_libraries(renderer_giga_voxel_coverage_test PRIVATE renderer util GTest::gtest_main ${GTEST_LIBRARIES})
mi_apply_app_manifest(renderer_giga_voxel_coverage_test)
add_test(NAME renderer_giga_voxel_coverage COMMAND renderer_giga_voxel_coverage_test)

add_executable(renderer_giga_voxel_bounds_tree_test renderer/test_giga_voxel_bounds_tree.cpp)
target_link_libraries(renderer_giga_voxel_bounds_tree_test PRIVATE renderer util GTest::gtest_main ${GTEST_LIBRARIES})
mi_apply_app_manifest(renderer_giga_voxel_bounds_tree_test)
add_test(NAME renderer_giga_voxel_bounds_tree COMMAND renderer_giga_voxel_bounds_tree_test)

# MacroMC - World (chunk / palette / subchunk / worldgen)
add_executable(macromc_world_test macromc/world_test.cpp macromc/macro_terrain_test.cpp)
target_link_libraries(macromc_world_test PRIVATE macromc_world macromc_worldgen macromc_registry core infra ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_world_test)
add_test(NAME macromc_world COMMAND macromc_world_test)

# MacroMC - Registry
add_executable(macromc_registry_test macromc/registry_test.cpp)
target_link_libraries(macromc_registry_test PRIVATE macromc_registry core ${GTEST_LIBRARIES})
add_test(NAME macromc_registry COMMAND macromc_registry_test)

# MacroMC - Greedy Meshing (CPU algorithm + multi-threaded scheduler)
add_executable(macromc_greedy_meshing_test macromc/greedy_meshing_test.cpp)
target_link_libraries(macromc_greedy_meshing_test PRIVATE
    macromc_meshing macromc_world macromc_registry macromc_gigavoxel_bridge core infra ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_greedy_meshing_test)
add_test(NAME macromc_greedy_meshing COMMAND macromc_greedy_meshing_test)

# MacroMC - Archive (SQLite world storage, async exact / LOD records)
find_package(unofficial-sqlite3 CONFIG REQUIRED)
add_executable(macromc_archive_test macromc/archive_test.cpp)
target_link_libraries(macromc_archive_test PRIVATE macromc_archive macromc_world core unofficial::sqlite3::sqlite3 GTest::gtest_main ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_archive_test)
add_test(NAME macromc_archive COMMAND macromc_archive_test)

# MacroMC - Streaming (envelope driver + registry + meshing, headless stress)
add_executable(macromc_streaming_test macromc/streaming_test.cpp)
target_link_libraries(macromc_streaming_test PRIVATE
    macromc_meshing macromc_world macromc_worldgen macromc_registry core infra ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_streaming_test)
add_test(NAME macromc_streaming COMMAND macromc_streaming_test)

# MacroMC - Voxel physics (Jolt static block geometry for ray queries)
find_package(Jolt CONFIG REQUIRED)
add_executable(macromc_voxel_physics_test macromc/voxel_physics_test.cpp)
target_link_libraries(macromc_voxel_physics_test PRIVATE
    macromc_physics macromc_meshing macromc_world macromc_registry core infra ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_voxel_physics_test)
add_test(NAME macromc_voxel_physics COMMAND macromc_voxel_physics_test)

# MacroMC - Profiler (timers + counters + gauges, thread-local merge)
add_executable(macromc_profiler_test macromc/profiler_test.cpp)
target_link_libraries(macromc_profiler_test PRIVATE
    macromc_prof core infra ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_profiler_test)
add_test(NAME macromc_profiler COMMAND macromc_profiler_test)

# MacroMC - Input accumulator (view/gameplay consumption, gating, focus loss)
add_executable(macromc_input_test macromc/input_accumulator_test.cpp)
target_link_libraries(macromc_input_test PRIVATE
    macromc_input ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_input_test)
add_test(NAME macromc_input COMMAND macromc_input_test)

# MacroMC - Gameplay actions (semantic actions + rebindable mapping)
add_executable(macromc_gameplay_action_test macromc/gameplay_action_test.cpp)
target_link_libraries(macromc_gameplay_action_test PRIVATE
    macromc_input ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_gameplay_action_test)
add_test(NAME macromc_gameplay_action COMMAND macromc_gameplay_action_test)

# MacroMC - Player entity (fly camera movement + look)
add_executable(macromc_player_entity_test macromc/player_entity_test.cpp)
target_link_libraries(macromc_player_entity_test PRIVATE
    macromc_gameplay ${GTEST_LIBRARIES})
mi_apply_app_manifest(macromc_player_entity_test)
add_test(NAME macromc_player_entity COMMAND macromc_player_entity_test)

# MacroMC - LOD (hierarchy keys, deterministic simplification, LOD meshing)
add_executable(macromc_lod_test macromc/lod_test.cpp)
target_link_libraries(macromc_lod_test PRIVATE
    macromc_lod core infra GTest::gtest_main)
mi_apply_app_manifest(macromc_lod_test)
add_test(NAME macromc_lod COMMAND macromc_lod_test)
