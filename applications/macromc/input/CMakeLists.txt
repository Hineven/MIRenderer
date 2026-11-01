# macromc_input: the single input entry point for macromc.
# Pure-logic accumulator (unit-testable, no window) + GLFW adapter that maps
# events to backend-neutral types and chains existing GLFW callbacks (ImGui).
cmake_minimum_required(VERSION 3.27)

add_library(macromc_input STATIC
    src/input_accumulator.cpp
    src/input_adapter.cpp
    src/gameplay_action.cpp
)

target_include_directories(macromc_input PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(macromc_input PUBLIC
    glfw
    glm::glm
    core
    macromc_public_headers
)

if(MSVC)
    target_compile_options(macromc_input PRIVATE /FS /Z7)
endif()
