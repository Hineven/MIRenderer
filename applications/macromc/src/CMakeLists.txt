# MacroMC main application — tick-pacing-driven voxel host.
set(SOURCES
    main.cpp
    macromc_app.cpp
    macromc_app.h
    macromc_app_commands.cpp
    macromc_config.cpp
    macromc_config.h
    macromc_zmq.cpp
    macromc_zmq.h
    render_thread_context.cpp
    render_thread_context.h
    render_command.h
    gigavoxel_shell_registry.cpp
    gigavoxel_shell_registry.h
    gigavoxel_shell_handle.h
    lfc_generation_service.cpp
    lfc_generation_service.h
    selection_box.cpp
    selection_box.h
)

add_executable(macromc_app ${SOURCES})
mi_apply_app_manifest(macromc_app)

add_resources(macromc_app shaders "../shaders/*.hlsl")

# Crash stack traces (headless debugging without an attached debugger).
find_package(cpptrace CONFIG REQUIRED)
find_package(argparse CONFIG REQUIRED)
# The physics module links Jolt privately; its exported link interface still
# names Jolt::Jolt, which has to be visible in this directory.
find_package(Jolt CONFIG REQUIRED)

target_link_libraries(macromc_app PUBLIC
    infra core rhi rdg renderer util glfw app_zmq
    macromc_registry macromc_world macromc_worldgen macromc_meshing
    macromc_gigavoxel_bridge
    macromc_physics
    macromc_archive macromc_lod
    macromc_input
    macromc_gameplay
    macromc_ui
    macromc_public_headers
    cpptrace::cpptrace
    argparse::argparse
)

# Expose the bypass flag to the preprocessor (defined in parent CMakeLists).
# macromc_app reads MACROMC_BYPASS_RENDER_THREAD at runtime via this define.
if(MACROMC_BYPASS_RENDER_THREAD)
    target_compile_definitions(macromc_app PRIVATE MACROMC_BYPASS_RENDER_THREAD=1)
endif()

# MSVC parallel compilation PDB lock fix (consistent with other macromc libs).
if(MSVC)
    target_compile_options(macromc_app PRIVATE /FS /Z7)
endif()

# Fixed-request LFC generation driver. This target does not initialize RHI.
add_executable(macromc_lfc_headless
    lfc_generation_headless.cpp
    lfc_generation_service.cpp
    lfc_generation_service.h
)
mi_apply_app_manifest(macromc_lfc_headless)
target_link_libraries(macromc_lfc_headless PRIVATE
    infra core renderer
    macromc_registry macromc_world macromc_worldgen macromc_meshing
    macromc_gigavoxel_bridge macromc_archive macromc_lod macromc_public_headers
)
if(MSVC)
    target_compile_options(macromc_lfc_headless PRIVATE /FS /Z7)
endif()

# Copy the Nsight Aftermath runtime DLL next to the executable when Aftermath
# is enabled (the rhi static lib cannot place it at the exe dir itself).
if(WIN32 AND MI_ENABLE_AFTERMATH AND DEFINED MI_AFTERMATH_DLL)
    add_custom_command(TARGET macromc_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MI_AFTERMATH_DLL}" $<TARGET_FILE_DIR:macromc_app>
        COMMENT "Copying GFSDK_Aftermath_Lib.x64.dll to output directory"
    )
endif()
