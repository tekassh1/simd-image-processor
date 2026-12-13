
cmake_minimum_required(VERSION 3.16)

project(ImageProcessor LANGUAGES C CXX)

include(ExternalProject)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(JPEG_TURBO_VERSION 3.2.1)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(WARNING "Project is expected to be built with clang (current: ${CMAKE_CXX_COMPILER_ID})")
endif()

set(JPEG_TURBO_INSTALL_DIR
    "${CMAKE_BINARY_DIR}/_deps/libjpeg-turbo"
)

set(JPEG_TURBO_LIBRARY
    "${JPEG_TURBO_INSTALL_DIR}/${CMAKE_INSTALL_LIBDIR}/${CMAKE_STATIC_LIBRARY_PREFIX}jpeg${CMAKE_STATIC_LIBRARY_SUFFIX}"
)

ExternalProject_Add(libjpeg-turbo
    GIT_REPOSITORY https://github.com/libjpeg-turbo/libjpeg-turbo.git
    GIT_TAG ${JPEG_TURBO_VERSION}
    GIT_SHALLOW TRUE

    PREFIX "${CMAKE_BINARY_DIR}/_deps/libjpeg-turbo-build"

    CMAKE_ARGS
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_INSTALL_PREFIX=${JPEG_TURBO_INSTALL_DIR}
        -DCMAKE_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DENABLE_SHARED=OFF
        -DENABLE_STATIC=ON
        -DWITH_SIMD=ON
        -DWITH_TURBOJPEG=OFF
        -DWITH_TOOLS=OFF
        -DWITH_TESTS=OFF

    BUILD_BYPRODUCTS "${JPEG_TURBO_LIBRARY}"
)

file(MAKE_DIRECTORY "${JPEG_TURBO_INSTALL_DIR}/include")

add_library(jpeg-turbo-static STATIC IMPORTED GLOBAL)

set_target_properties(jpeg-turbo-static PROPERTIES
    IMPORTED_LOCATION "${JPEG_TURBO_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${JPEG_TURBO_INSTALL_DIR}/include"
)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/*.cpp"
)

add_executable(imgp ${SOURCES})
add_dependencies(imgp libjpeg-turbo)
target_include_directories(imgp PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_compile_options(imgp PRIVATE
    -Wall
    -Werror
    -g
    -fsanitize=address,undefined,leak
    -O3
    -mavx2
)

set_source_files_properties(
    ${CMAKE_SOURCE_DIR}/src/simd/processor.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2"
)

target_link_options(imgp PRIVATE
    -fsanitize=address,undefined,leak
)

target_link_libraries(imgp PRIVATE
    jpeg-turbo-static
)
