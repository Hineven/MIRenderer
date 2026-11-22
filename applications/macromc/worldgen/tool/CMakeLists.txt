# MacroMC offline terrain tool: generate / export / smoke-check the pipeline.
# CPU-only; no renderer or window dependencies.
add_executable(macromc_terrain_tool terrain_tool.cpp)

# Embed the comctl32 v6 manifest: mi core imports TaskDialogIndirect (comctl32
# ordinal 345), which only resolves when the v6 common-controls assembly is
# activated. Without it the exe fails to load with STATUS_ORDINAL_NOT_FOUND.
mi_apply_app_manifest(macromc_terrain_tool)

target_link_libraries(macromc_terrain_tool PRIVATE
    macromc_worldgen
    macromc_world
    macromc_registry
    core
    infra
)

if(MSVC)
    target_compile_options(macromc_terrain_tool PRIVATE /FS /Z7)
    target_link_libraries(macromc_terrain_tool PRIVATE psapi)
endif()