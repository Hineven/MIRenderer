# MacroMC Archive Module
cmake_minimum_required(VERSION 3.27)

find_package(unofficial-sqlite3 CONFIG REQUIRED)

add_library(macromc_archive STATIC
    src/archive.cpp
    src/archive_store.cpp
)

target_include_directories(macromc_archive PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(macromc_archive PUBLIC
    core
    macromc_world
    macromc_prof
    macromc_public_headers
    xxHash::xxhash
)

target_link_libraries(macromc_archive PRIVATE
    unofficial::sqlite3::sqlite3
)

if(MSVC)
    target_compile_options(macromc_archive PRIVATE /FS /Z7)
endif()
