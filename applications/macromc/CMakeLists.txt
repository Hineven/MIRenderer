# MacroMC Application
cmake_minimum_required(VERSION 3.27)

# Shared macromc helper aggregate header (re-exports common mi core helpers).
# INTERFACE library: just an include path, no compiled artefact.
add_library(macromc_public_headers INTERFACE)
target_include_directories(macromc_public_headers INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Gameplay/render thread split toggle (THREAD_MODEL.md). OFF = real three-thread
# split (main/gameplay/render), the default development mode. ON = single-
# threaded bypass for debugging (all RHI asserts see one thread).
option(MACROMC_BYPASS_RENDER_THREAD "Run MacroMC single-threaded (merge gameplay/render)" OFF)
option(MACROMC_ENABLE_DEBUG_UI "Build the MacroMC debug UI and ImGui backend" ON)
if(MACROMC_BYPASS_RENDER_THREAD)
    set(MACROMC_BYPASS_RENDER_THREAD_DEFINE MACROMC_BYPASS_RENDER_THREAD=1)
    message(STATUS "MacroMC: render thread BYPASSED (single-threaded debug mode)")
else()
    message(STATUS "MacroMC: gameplay/render thread split ENABLED")
endif()

# Subdirectories
# profiler is the lowest macromc module (depends only on core); every other
# module links it, so it must be declared first.
add_subdirectory(profiler)
add_subdirectory(registry)
add_subdirectory(world)
add_subdirectory(archive)
add_subdirectory(worldgen)
add_subdirectory(meshing)
add_subdirectory(physics)
add_subdirectory(lod)
add_subdirectory(gigavoxel_bridge)
add_subdirectory(input)
add_subdirectory(gameplay)
add_subdirectory(ui)

# Main application
add_subdirectory(src)

# Vanilla block texture sources for the real atlas baker (extracted from the
# Minecraft 1.20.4 client jar). The copy keeps the repo-relative path
# applications/macromc/assets/textures/blocks under <build>/resources, matching
# the baker's resource-relative lookup; debug builds read the source tree
# directly via MI_PROJECT_ROOT.
add_resources(macromc_app block_textures "assets/textures/blocks/*.png")
