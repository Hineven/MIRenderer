# MacroMC declarative UI SDK.
#
# The app-facing API is backend agnostic: the module owns the UI tree, layout
# and input-independent state; ImGui is only the first IUiBackend
# implementation. Public headers must not include <imgui.h>.

find_package(imgui REQUIRED)

set(SOURCES
    src/ui_types.cpp
    src/ui_builder.cpp
    src/ui_layout.cpp
    src/ui_host.cpp
    src/log_buffer.cpp
    src/console_panel.cpp
    src/status_panel.cpp
    src/imgui_backend.cpp
)

add_library(macromc_ui STATIC ${SOURCES})
target_include_directories(macromc_ui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries(macromc_ui
    PUBLIC core infra rhi rdg glm::glm
    PRIVATE imgui::imgui glfw
)

add_resources(macromc_ui ui_shaders "shaders/*.hlsl")

if(MSVC)
    target_compile_options(macromc_ui PRIVATE /FS /Z7)
endif()
