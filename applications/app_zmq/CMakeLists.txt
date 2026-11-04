add_library(app_zmq STATIC
    app_zmq_server.cpp
    app_zmq_server.h
)

find_package(ZeroMQ CONFIG REQUIRED)
find_package(cppzmq CONFIG REQUIRED)

target_include_directories(app_zmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(app_zmq PUBLIC
    infra core renderer
    libzmq libzmq-static cppzmq cppzmq-static
)
