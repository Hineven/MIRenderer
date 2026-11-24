# macromc_gigavoxel_bridge: converts macromc CPU meshing output into the
# renderer-layer GigaVoxel format and builds the block atlas (vanilla texture
# baker plus the solid-color placeholder). Shared by macromc_app and 3d_viewer.
cmake_minimum_required(VERSION 3.27)

add_library(macromc_gigavoxel_bridge STATIC
    src/gigavoxel_bridge.cpp
)

target_include_directories(macromc_gigavoxel_bridge PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# util: TextureLoader::LoadFromFile decodes the block atlas PNGs.
target_link_libraries(macromc_gigavoxel_bridge PUBLIC
    macromc_meshing
    macromc_registry
    renderer
    core
    util
    glm::glm
)

if(MSVC)
    target_compile_options(macromc_gigavoxel_bridge PRIVATE /FS /Z7)
endif()
