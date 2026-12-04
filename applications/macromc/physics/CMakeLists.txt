# macromc_physics: static block geometry for CPU ray queries (Jolt Physics).
# Pure host computation; no RHI/renderer dependency.
cmake_minimum_required(VERSION 3.27)

find_package(Jolt CONFIG REQUIRED)

# The physics world hands Jolt world positions in double. They keep their
# precision far from the world origin only with a Jolt built with
# JPH_DOUBLE_PRECISION, which the vcpkg port does not build: the double
# precision one is the overlay port in cmake/vcpkg-overlay/joltphysics.
get_target_property(MI_JOLT_COMPILE_DEFINITIONS Jolt::Jolt INTERFACE_COMPILE_DEFINITIONS)
if(NOT "JPH_DOUBLE_PRECISION" IN_LIST MI_JOLT_COMPILE_DEFINITIONS)
    get_filename_component(MI_JOLT_OVERLAY_PORT "${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/vcpkg-overlay/joltphysics" ABSOLUTE)
    message(FATAL_ERROR
        "The Jolt that was found is built in single precision. From the vcpkg root, install the "
        "double precision overlay port first:\n"
        "  vcpkg remove joltphysics:x64-windows\n"
        "  vcpkg install joltphysics:x64-windows --overlay-ports=${MI_JOLT_OVERLAY_PORT}")
endif()
unset(MI_JOLT_COMPILE_DEFINITIONS)

add_library(macromc_physics STATIC
    src/voxel_physics_world.cpp
)

target_include_directories(macromc_physics PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(macromc_physics PUBLIC
    core
    macromc_registry
    macromc_meshing
    macromc_public_headers
    glm::glm
)

# Jolt stays private: its types appear in the sources only.
target_link_libraries(macromc_physics PRIVATE Jolt::Jolt)

if(MSVC)
    target_compile_options(macromc_physics PRIVATE /FS /Z7)
endif()
