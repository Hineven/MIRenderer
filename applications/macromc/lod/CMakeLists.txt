# MacroMC LOD generation and meshing
cmake_minimum_required(VERSION 3.27)

add_library(macromc_lod STATIC
    src/lod.cpp
)

target_include_directories(macromc_lod PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(macromc_lod PUBLIC
    core
    macromc_world
    macromc_registry
    macromc_meshing
    xxHash::xxhash
)

if(MSVC)
    target_compile_options(macromc_lod PRIVATE /FS /Z7)
endif()
