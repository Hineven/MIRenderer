# MacroMC Worldgen Module
cmake_minimum_required(VERSION 3.27)

add_library(macromc_worldgen STATIC
    src/perlin_noise.cpp
    src/simple_terrain_worldgen.cpp
    src/empty_worldgen.cpp
    src/macro_terrain.cpp
    src/macro_terrain_synthesis.cpp
    src/macro_terrain_erosion.cpp
    src/macro_terrain_maps.cpp
    src/meso_tile.cpp
    src/macro_terrain_worldgen.cpp
)

target_include_directories(macromc_worldgen PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# zstd compresses macro terrain planes for archive persistence (already present
# as a transitive dependency; no new install required).
find_package(zstd CONFIG REQUIRED)

target_link_libraries(macromc_worldgen PUBLIC
    core
    macromc_world
    macromc_registry
    macromc_prof
    macromc_public_headers
    glm::glm
)
target_link_libraries(macromc_worldgen PRIVATE zstd::libzstd macromc_archive)

# Fix MSVC PDB lock
if(MSVC)
    target_compile_options(macromc_worldgen PRIVATE /FS /Z7)
endif()

# Offline terrain generation / export / smoke-check tool (no GPU, no window).
add_subdirectory(tool)
