add_subdirectory(app_zmq)

add_subdirectory(3d_viewer)

add_subdirectory(min_capture_test)

# Experimental, not checked in (see .gitignore).
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/raster_display)
    add_subdirectory(raster_display)
endif()

add_subdirectory(macromc)
