# MacroMC debug UI.
#
# The debug UI is ImGui code: one DebugUi class, split by window over the
# sources of src/. The application only sees include/ui/debug_ui.h, which
# does not include <imgui.h>, and hands over one snapshot per frame.

if(MACROMC_ENABLE_DEBUG_UI)
    find_package(imgui REQUIRED)
endif()

# The base sources need no ImGui. They stay in the build with the UI off, as
# the application links the library either way.
set(SOURCES
    src/log_buffer.cpp
    src/time_series.cpp
    src/image.cpp
    src/command_completion.cpp
    src/terrain_map.cpp
    src/debug_ui.cpp
)
set(UI_SOURCES
    src/imgui_renderer.cpp
    src/console_window.cpp
    src/debug_window.cpp
    src/profiler_window.cpp
    src/terrain_window.cpp
    src/commands_window.cpp
    src/widgets.cpp
)
if(MACROMC_ENABLE_DEBUG_UI)
    list(APPEND SOURCES ${UI_SOURCES})
endif()

add_library(macromc_ui STATIC ${SOURCES})
target_include_directories(macromc_ui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(macromc_ui PUBLIC
    MACROMC_ENABLE_DEBUG_UI=$<BOOL:${MACROMC_ENABLE_DEBUG_UI}>)

# The terrain map reads the macro terrain planes.
target_link_libraries(macromc_ui
    PUBLIC core infra rhi rdg renderer glm::glm macromc_worldgen
)
if(MACROMC_ENABLE_DEBUG_UI)
    target_link_libraries(macromc_ui PRIVATE imgui::imgui glfw)
    add_resources(macromc_ui ui_shaders "shaders/*.hlsl")
endif()

if(MSVC)
    target_compile_options(macromc_ui PRIVATE /FS /Z7)
endif()
