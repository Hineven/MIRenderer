cmake_minimum_required(VERSION 3.27.0)

project(MI)

option(MI_USE_VCPKG_VMA_HPP "Use VMA-HPP from vcpkg" OFF)

enable_language(CXX)
set(CMAKE_CXX_STANDARD 26)

# Extra CMake modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Helper utilities
include(cmake/AddResources.cmake)

message(STATUS "CMAKE_CXX_COMPILER_ID: ${CMAKE_CXX_COMPILER_ID}")
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "MSVC")
    # Warning as error
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4")
    # __VA_OPT__ support
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Zc:preprocessor")
elseif("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
    # ...
else()
    message(FATAL_ERROR "Only MSVC and GNU compilers are supported.")
endif()

# Platform macros & checks
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "MSVC")
    add_definitions(-DMI_COMPILER_MSVC)
    # Disable stupid minmax macros
    add_definitions(-DNOMINMAX)
    # Disable C4127, which is triggered by mi_check with constant conditions
    # This is stupid, because it is impossible to detect if a condition is constant at compile time in C++ compiled by MSVC
    add_definitions(-wd4127)
    # Log MSVC version
    message(STATUS "MSVC version: ${CMAKE_CXX_COMPILER_VERSION}")
    # Check if the version is higher than 19.44, which is good enough for our needs. Sometimes, the use of static_assert()
    # triggers false compiler errors in older versions of MSVC, which is a known issue. We need to ensure that the compiler version is new enough to avoid this problem.
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.44)
        message(FATAL_ERROR
                "MSVC version < 19.44 is not supported."
                "Your compiler version (currently): ${CMAKE_CXX_COMPILER_VERSION}"
                "Update your Visual Studio to the latest version to get a compatible MSVC version."
        )
    endif()
endif()
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
    add_definitions(-DMI_COMPILER_GNU)
    # Version > 13
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
        message(FATAL_ERROR
                "GCC version < 14 is not supported."
                "Current version: ${CMAKE_CXX_COMPILER_VERSION}"
        )
    endif()
endif()

# For code to access project root (in debug builds)
add_compile_definitions($<$<CONFIG:Debug>:MI_PROJECT_ROOT="${CMAKE_SOURCE_DIR}"> $<$<CONFIG:RelWithDebInfo>:MI_PROJECT_ROOT="${CMAKE_SOURCE_DIR}">)


# Global profiling toggle: enable GPU timestamp queries in all builds for easier profiling.
# Note: this can introduce performance overhead, so only enable when needed.
option(MI_ENABLE_TIMESTAMP "Enable timestamp queries globally (except Release build)" ON)
if(MI_ENABLE_TIMESTAMP)
    message(STATUS "Timestamp queries enabled globally.")
    add_compile_definitions($<$<CONFIG:Debug>:MI_ENABLE_TIMESTAMP> $<$<CONFIG:RelWithDebInfo>:MI_ENABLE_TIMESTAMP>)
endif()

# Global shader debugging mode toggle: enable shader debugging features in all builds for easier debugging.
# Note: this can introduce performance overhead, so only enable when needed.
option(MI_ENABLE_SHADER_DEBUGGING "Enable shader debugging features globally (except Release build)" ON)
if(MI_ENABLE_SHADER_DEBUGGING)
    message(STATUS "Shader debugging features enabled globally.")
    add_compile_definitions($<$<CONFIG:Debug>:MI_ENABLE_SHADER_DEBUGGING> $<$<CONFIG:RelWithDebInfo>:MI_ENABLE_SHADER_DEBUGGING>)
endif()

# Name RHI objects with human-readable names for easier debugging in graphics debuggers.
# Note: this can introduce a little performance overhead, so only enable when needed.
option(MI_ENABLE_RHI_OBJECT_NAMING "Enable RHI object naming for easier debugging (except Release build)" ON)
if(MI_ENABLE_RHI_OBJECT_NAMING)
    message(STATUS "RHI object naming enabled.")
    add_compile_definitions($<$<CONFIG:Debug>:MI_ENABLE_RHI_OBJECT_NAMING> $<$<CONFIG:RelWithDebInfo>:MI_ENABLE_RHI_OBJECT_NAMING>)
endif()

option(MI_ENABLE_COMPLIER_ADDRESS_SANITIZER "Enable address sanitizer in debug builds" OFF)
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "MSVC")
    # Address sanitizer support. Enabled only on debug builds.
    if(CMAKE_BUILD_TYPE STREQUAL "Debug" AND MI_ENABLE_COMPLIER_ADDRESS_SANITIZER)
        message(STATUS "Address Sanitizer enabled.")
        add_compile_options(/fsanitize=address /Zi)
    endif()
endif()

##################
#  Dependencies  #
##################
# Emit include directories for vma
if(NOT MI_USE_VCPKG_VMA_HPP)
    # Use submodule for VMA and VMA-HPP
    add_subdirectory(external/VulkanMemoryAllocator-Hpp)
    set(VMA_HPP_TARGET_NAME VulkanMemoryAllocator-Hpp::VulkanMemoryAllocator-Hpp)
    # VulkanMemoryAllocator is a dependency of VMA-HPP, so no need to find it separately
else()
    # Try to use VMA-HPP from vcpkg
    # Note: currently VMA-HPP on vcpkg is not up to date with the latest VMA version, causing compilation errors.
    find_package(VulkanMemoryAllocator REQUIRED GLOBAL)
    find_package(unofficial-vulkan-memory-allocator-hpp REQUIRED GLOBAL)
    set(VMA_HPP_TARGET_NAME unofficial::VulkanMemoryAllocator-Hpp::VulkanMemoryAllocator-Hpp)
endif()
# Emit found VMA version
message(STATUS "Found Vulkan Memory Allocator version: ${VulkanMemoryAllocator_VERSION}")
find_package(glm REQUIRED GLOBAL)

# DXC paths may have been cached from vcpkg by older configurations. Resolve
# the SDK components afresh so import libraries and runtime DLLs stay aligned.
unset(Vulkan_dxc_LIBRARY CACHE)
unset(Vulkan_dxc_DEBUG_LIBRARY CACHE)
unset(Vulkan_dxc_EXECUTABLE CACHE)
find_package(Vulkan REQUIRED GLOBAL COMPONENTS dxc SPIRV-Tools GLOBAL)

# Emit found Vulkan SDK version
message(STATUS "Found Vulkan SDK version: ${Vulkan_VERSION}")

# GLFW for cross platform window creation and input handling
find_package(glfw3 CONFIG REQUIRED GLOBAL)

# Prefer integrated DXC from Vulkan SDK, then Windows Dev Kit DXC, finally standalone DXC
if(Vulkan_dxc_FOUND AND Vulkan_dxc_LIBRARY AND Vulkan_dxc_DEBUG_LIBRARY)
    message(STATUS "Using integrated dxc within Vulkan SDK")
    set(dxc_library_target Vulkan::dxc_lib)
    find_file(MI_DXC_RUNTIME_LIBRARY
        NAMES dxcompiler.dll
        HINTS "$ENV{VULKAN_SDK}/bin"
        NO_DEFAULT_PATH
        REQUIRED
    )
    message(STATUS "DXC import library: ${Vulkan_dxc_LIBRARY}")
    message(STATUS "DXC runtime library: ${MI_DXC_RUNTIME_LIBRARY}")
else()
    find_package(DirectXShaderCompiler CONFIG QUIET)
    if(DirectXShaderCompiler_FOUND)
        message(STATUS "Using Windows Dev Kit dxc")
        set(dxc_library_target Microsoft::DirectXShaderCompiler)
    else()
        message(STATUS "No Vulkan SDK or Windows Dev Kit dxc found, using standalone DXC")
        find_package(directx-dxc CONFIG REQUIRED GLOBAL)
        set(dxc_library_target Microsoft::DirectXShaderCompiler)
    endif()
endif()

# Simple external packages
find_package(xxHash CONFIG REQUIRED)

# Simple implementation for the infrastracture abstraction within MI
# Doing environment specific stuff.
add_subdirectory(infra_impl)

# Core implementations
add_subdirectory(mi)

# tests
add_subdirectory(tests)

# application executables
add_subdirectory(applications)