cmake_minimum_required(VERSION 3.24)
project(ccgi VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CCGI_BUILD_TESTS "Build the unit tests" ON)
option(CCGI_WERROR "Treat warnings as errors" OFF)
set(CCGI_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. 'address,undefined' or 'thread'")

# Settings shared by every target of the port.
add_library(ccgi_options INTERFACE)
target_compile_features(ccgi_options INTERFACE cxx_std_20)
if(MSVC)
  target_compile_options(ccgi_options INTERFACE /W4 /permissive- /fp:precise)
  if(CCGI_WERROR)
    target_compile_options(ccgi_options INTERFACE /WX)
  endif()
else()
  # The Java code is strictfp and its results are the reference: keep IEEE
  # semantics, i.e. no fast-math and no fused multiply-add contraction.
  target_compile_options(ccgi_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
                                                -ffp-contract=off)
  if(CCGI_WERROR)
    target_compile_options(ccgi_options INTERFACE -Werror)
  endif()
  if(CCGI_SANITIZE)
    target_compile_options(ccgi_options INTERFACE -fsanitize=${CCGI_SANITIZE} -fno-omit-frame-pointer
                                                  -fno-sanitize-recover=all)
    target_link_options(ccgi_options INTERFACE -fsanitize=${CCGI_SANITIZE})
  endif()
endif()

find_package(ZLIB REQUIRED)

add_library(ccgi
  src/version.cpp
  src/io/text_file.cpp
)
add_library(ccgi::ccgi ALIAS ccgi)
target_include_directories(ccgi PUBLIC include)
target_link_libraries(ccgi PUBLIC ccgi_options PRIVATE ZLIB::ZLIB)
target_compile_definitions(ccgi PRIVATE CCGI_VERSION="${PROJECT_VERSION}")

if(CCGI_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
