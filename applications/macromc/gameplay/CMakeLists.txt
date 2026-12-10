# macromc_gameplay: gameplay-side entity state and behavior.
# Pure host code (no RHI); consumes PlayerIntent produced by the frame thread.
cmake_minimum_required(VERSION 3.27)

add_library(macromc_gameplay STATIC
    src/day_night_cycle.cpp
    src/player_entity.cpp
)

target_include_directories(macromc_gameplay PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(macromc_gameplay PUBLIC
    macromc_public_headers
    core
    glm::glm
)

if(MSVC)
    target_compile_options(macromc_gameplay PRIVATE /FS /Z7)
endif()
