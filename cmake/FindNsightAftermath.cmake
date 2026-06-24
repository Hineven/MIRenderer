# FindNsightAftermath.cmake
# ----------------------------------------------------------------------
# Locates the NVIDIA Nsight Aftermath SDK (GPU crash dump capture).
#
# The SDK typically ships bundled with Nsight Graphics under
#   <NsightGraphics>/SDKs/NsightAftermathSDK/<version>/{include,lib}
# It is also available as a standalone download from NVIDIA developer.
#
# Search order (first hit wins, but if multiple versions are found under one
# root the highest version is preferred):
#   1. MI_NSIGHT_GRAPHICS_DIR            (cache variable, explicit override)
#   2. NSIGHT_GRAPHICS_DIR / NSIGHT_GRAPHICS_HOME env vars
#   3. Default install roots, globbed for any "Nsight Graphics <ver>".
#      Roots searched on Windows:
#        - C:/Program Files/NVIDIA Corporation
#        - C:/Program Files (x86)/NVIDIA Corporation
#        - $ENV{ProgramFiles}/NVIDIA Corporation
#        - $ENV{ProgramFiles(x86)}/NVIDIA Corporation
#        - D:/Program Files/NVIDIA Corporation   (common secondary drive)
#      Roots searched elsewhere: $ENV{HOME}, /opt, /usr/local
#   4. Standalone Aftermath SDK roots (NVIDIA developer download layout),
#      globbed for "GFSDK_Aftermath_SDK*" / "NsightAftermathSDK*":
#        - C:/Program Files/NVIDIA Corporation
#        - C:/Program Files (x86)/NVIDIA Corporation
#        - $ENV{HOME}
#
# Result variables (all cache variables so reconfigure is stable):
#   MI_NSIGHT_GRAPHICS_DIR   - the Nsight Graphics install root (empty if the
#                              SDK was found standalone, not via Nsight Graphics)
#   MI_AFTERMATH_SDK_DIR     - the resolved SDK dir containing include/ + lib/
#   MI_AFTERMATH_INCLUDE_DIR - <SDK_DIR>/include
#   MI_AFTERMATH_LIB_DIR     - <SDK_DIR>/lib/x64 (Windows) or lib (other)
#   MI_AFTERMATH_DLL         - path to GFSDK_Aftermath_Lib.x64.dll (Windows only)
#   NsightAftermath_FOUND    - TRUE if the SDK (headers + lib) was located
#
# Version preference: when several versioned subdirectories exist under one
# search hit, the one with the highest version number (parsed from the dir
# name) is chosen. Non-version-named dirs are treated as version 0.

include(FindPackageHandleStandardArgs)

# ---- helpers ---------------------------------------------------------------

# Try to interpret `dir_name` as a version (e.g. "2026.2.0" or "2025.5.0.251114")
# and push it as a normalized comparable string via `out_var`. Non-parseable
# names yield "0". Numeric components are zero-padded to keep lexical string
# compare consistent with numeric compare (e.g. "10" > "9").
function(_nsight_aftermath_parse_version dir_name out_var)
    string(REGEX REPLACE "[^0-9.].*$" "" base "${dir_name}")     # strip suffixes
    string(REGEX REPLACE "[^0-9.]" "" base "${base}")            # keep digits+dots
    if(base STREQUAL "")
        set(${out_var} "0" PARENT_SCOPE)
        return()
    endif()
    set(padded "")
    string(REPLACE "." ";" parts "${base}")
    foreach(p IN LISTS parts)
        string(STRIP "${p}" p)
        # pad to 6 digits so 2026.10 sorts after 2026.2
        string(REGEX REPLACE "^0*([0-9])" "\\1" p "000000${p}")
        set(padded "${padded}.${p}")
    endforeach()
    set(${out_var} "${padded}" PARENT_SCOPE)
endfunction()

# Among `dirs`, pick the one whose name parses to the highest version.
function(_nsight_aftermath_pick_latest dirs out_var)
    set(best "")
    set(best_ver "0")
    foreach(d IN LISTS dirs)
        get_filename_component(name "${d}" NAME)
        _nsight_aftermath_parse_version("${name}" ver)
        if(ver STRGREATER best_ver)
            set(best_ver "${ver}")
            set(best "${d}")
        endif()
    endforeach()
    if(best STREQUAL "" AND dirs)
        list(GET dirs 0 best)   # fallback: first listed
    endif()
    set(${out_var} "${best}" PARENT_SCOPE)
endfunction()

# Validate that `sdk_dir` actually contains a usable Aftermath SDK
# (GFSDK_Aftermath.h under include/, the .lib under lib/). Sets `ok` in PARENT.
function(_nsight_aftermath_validate sdk_dir out_ok)
    set(ok FALSE)
    if(EXISTS "${sdk_dir}/include/GFSDK_Aftermath.h")
        if(WIN32)
            if(EXISTS "${sdk_dir}/lib/x64/GFSDK_Aftermath_Lib.x64.lib")
                set(ok TRUE)
            endif()
        else()
            # On non-Windows the lib may live directly under lib/ or lib64/.
            if(EXISTS "${sdk_dir}/lib/GFSDK_Aftermath_Lib.x64.lib"
               OR EXISTS "${sdk_dir}/lib64/GFSDK_Aftermath_Lib.x64.lib"
               OR EXISTS "${sdk_dir}/lib")
                set(ok TRUE)
            endif()
        endif()
    endif()
    set(${out_ok} "${ok}" PARENT_SCOPE)
endfunction()

# ---- candidate roots -------------------------------------------------------

set(_nsight_aftermath_ng_roots "")
if(WIN32)
    list(APPEND _nsight_aftermath_ng_roots
        "C:/Program Files/NVIDIA Corporation"
        "C:/Program Files (x86)/NVIDIA Corporation"
        "D:/Program Files/NVIDIA Corporation"
        "D:/Program Files (x86)/NVIDIA Corporation"
        "E:/Program Files/NVIDIA Corporation"
        "$ENV{ProgramFiles}/NVIDIA Corporation"
        "$ENV{ProgramFiles\(x86\)}/NVIDIA Corporation"
    )
else()
    list(APPEND _nsight_aftermath_ng_roots
        "$ENV{HOME}"
        "/opt"
        "/usr/local"
    )
endif()

# ---- 1. explicit override + 2. env vars ------------------------------------
# Remember whether the user (or a parent scope) explicitly asked for a specific
# Nsight Graphics dir, so we can (a) warn if it did not yield a usable SDK and
# (b) avoid overwriting the user's choice with an auto-detected fallback.
set(_nsight_aftermath_user_ng_dir "")
if(MI_NSIGHT_GRAPHICS_DIR)
    set(_nsight_aftermath_user_ng_dir "${MI_NSIGHT_GRAPHICS_DIR}")
endif()
set(_nsight_aftermath_ng_hints "")
if(MI_NSIGHT_GRAPHICS_DIR)
    list(APPEND _nsight_aftermath_ng_hints "${MI_NSIGHT_GRAPHICS_DIR}")
endif()
foreach(ev NSIGHT_GRAPHICS_DIR NSIGHT_GRAPHICS_HOME)
    if(DEFINED ENV{${ev}})
        list(APPEND _nsight_aftermath_ng_hints "$ENV{${ev}}")
    endif()
endforeach()

# ---- search ----------------------------------------------------------------
set(_nsight_aftermath_sdk_dir "")
set(_nsight_aftermath_ng_dir_resolved "")
set(_nsight_aftermath_found_via_hints FALSE)

# Search the Nsight Graphics bundled layout: <root>/Nsight Graphics */SDKs/NsightAftermathSDK/<ver>
# Pass 1: explicit hints (MI_NSIGHT_GRAPHICS_DIR / env vars).
foreach(hint IN LISTS _nsight_aftermath_ng_hints)
    file(GLOB _ng_dirs "${hint}" "${hint}/Nsight Graphics *")
    foreach(ng IN LISTS _ng_dirs)
        file(GLOB _sdk_dirs "${ng}/SDKs/NsightAftermathSDK/*")
        _nsight_aftermath_pick_latest("${_sdk_dirs}" _latest)
        if(_latest)
            _nsight_aftermath_validate("${_latest}" _ok)
            if(_ok)
                set(_nsight_aftermath_sdk_dir "${_latest}")
                set(_nsight_aftermath_ng_dir_resolved "${ng}")
                set(_nsight_aftermath_found_via_hints TRUE)
                break()
            endif()
        endif()
    endforeach()
    if(_nsight_aftermath_sdk_dir)
        break()
    endif()
endforeach()

# Pass 2: default install roots (auto-detection).
if(NOT _nsight_aftermath_sdk_dir)
    if(_nsight_aftermath_user_ng_dir)
        message(WARNING "FindNsightAftermath: MI_NSIGHT_GRAPHICS_DIR="
                "'${_nsight_aftermath_user_ng_dir}' did not contain a usable Aftermath SDK "
                "(expected .../SDKs/NsightAftermathSDK/<ver>/ with include/ + lib/x64/). "
                "Falling back to auto-detection across default install roots.")
    endif()
    foreach(root IN LISTS _nsight_aftermath_ng_roots)
        file(GLOB _ng_dirs "${root}/Nsight Graphics *")
        foreach(ng IN LISTS _ng_dirs)
            file(GLOB _sdk_dirs "${ng}/SDKs/NsightAftermathSDK/*")
            _nsight_aftermath_pick_latest("${_sdk_dirs}" _latest)
            if(_latest)
                _nsight_aftermath_validate("${_latest}" _ok)
                if(_ok)
                    set(_nsight_aftermath_sdk_dir "${_latest}")
                    set(_nsight_aftermath_ng_dir_resolved "${ng}")
                    break()
                endif()
            endif()
        endforeach()
        if(_nsight_aftermath_sdk_dir)
            break()
        endif()
    endforeach()
endif()

# Pass 3: fallback standalone Aftermath SDK download layout (not under NG).
if(NOT _nsight_aftermath_sdk_dir)
    set(_standalone_roots ${_nsight_aftermath_ng_roots})
    foreach(hint IN LISTS _nsight_aftermath_ng_hints)
        list(APPEND _standalone_roots "${hint}")
    endforeach()
    foreach(root IN LISTS _standalone_roots)
        file(GLOB _cand "${root}/GFSDK_Aftermath_SDK*"
                        "${root}/NsightAftermathSDK*"
                        "${root}/GFSDK_Aftermath*")
        foreach(c IN LISTS _cand)
            _nsight_aftermath_validate("${c}" _ok)
            if(_ok)
                set(_nsight_aftermath_sdk_dir "${c}")
                break()
            endif()
        endforeach()
        if(_nsight_aftermath_sdk_dir)
            break()
        endif()
    endforeach()
endif()

# ---- publish ---------------------------------------------------------------
if(_nsight_aftermath_sdk_dir)
    # Only FORCE-overwrite MI_NSIGHT_GRAPHICS_DIR when it was auto-detected
    # (user did not pass an explicit value). If the user specified one, keep it
    # so the next configure honors their intent even if it fell back to a
    # different root for the actual SDK.
    if(_nsight_aftermath_found_via_hints OR NOT _nsight_aftermath_user_ng_dir)
        set(MI_NSIGHT_GRAPHICS_DIR "${_nsight_aftermath_ng_dir_resolved}" CACHE PATH
            "Nsight Graphics install root (auto-detected; override to force a specific install)" FORCE)
    endif()
    set(MI_AFTERMATH_SDK_DIR   "${_nsight_aftermath_sdk_dir}"         CACHE PATH
        "Resolved Nsight Aftermath SDK directory" FORCE)
    set(MI_AFTERMATH_INCLUDE_DIR "${MI_AFTERMATH_SDK_DIR}/include"    CACHE PATH "Aftermath include dir" FORCE)
    if(WIN32)
        set(MI_AFTERMATH_LIB_DIR "${MI_AFTERMATH_SDK_DIR}/lib/x64"    CACHE PATH "Aftermath lib dir" FORCE)
        set(MI_AFTERMATH_DLL "${MI_AFTERMATH_LIB_DIR}/GFSDK_Aftermath_Lib.x64.dll" CACHE FILEPATH
            "Path to GFSDK_Aftermath_Lib.x64.dll" FORCE)
    else()
        if(EXISTS "${MI_AFTERMATH_SDK_DIR}/lib64")
            set(MI_AFTERMATH_LIB_DIR "${MI_AFTERMATH_SDK_DIR}/lib64"  CACHE PATH "Aftermath lib dir" FORCE)
        else()
            set(MI_AFTERMATH_LIB_DIR "${MI_AFTERMATH_SDK_DIR}/lib"    CACHE PATH "Aftermath lib dir" FORCE)
        endif()
    endif()
    set(NsightAftermath_FOUND TRUE)
else()
    set(NsightAftermath_FOUND FALSE)
endif()

find_package_handle_standard_args(NsightAftermath
    FOUND_VAR NsightAftermath_FOUND
    REQUIRED_VARS MI_AFTERMATH_SDK_DIR MI_AFTERMATH_INCLUDE_DIR MI_AFTERMATH_LIB_DIR)

if(NsightAftermath_FOUND AND NOT NsightAftermath_FIND_QUIETLY)
    message(STATUS "Nsight Aftermath SDK: ${MI_AFTERMATH_SDK_DIR}"
            " (via Nsight Graphics: ${MI_NSIGHT_GRAPHICS_DIR})")
endif()
