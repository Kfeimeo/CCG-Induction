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
option(CCGI_ENABLE_CUDA "Build the GPU backend of inside-outside (needs the CUDA toolkit)" OFF)
set(ccgi_modules_default OFF)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28 AND
   (CMAKE_GENERATOR MATCHES "^Ninja" OR CMAKE_GENERATOR MATCHES "^Visual Studio 1[78]") AND
   (MSVC_VERSION GREATER_EQUAL 1934 OR
    (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16 AND CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS)))
  set(ccgi_modules_default ON)
endif()
option(CCGI_ENABLE_MODULES "Build the C++20 ccgi.parser module" ${ccgi_modules_default})
if(CCGI_ENABLE_MODULES)
  if(CMAKE_VERSION VERSION_LESS 3.28)
    message(FATAL_ERROR "CCGI_ENABLE_MODULES requires CMake 3.28 or newer")
  endif()
  cmake_policy(SET CMP0155 NEW)
endif()
set(CCGI_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. 'address,undefined' or 'thread'")

# Settings shared by every target of the port.
add_library(ccgi_options INTERFACE)
target_compile_features(ccgi_options INTERFACE cxx_std_20)

if(MSVC)
  # /utf-8: the sources are UTF-8 and hold non-ASCII string literals; without it
  # MSVC reads them in the system code page.
  target_compile_options(ccgi_options INTERFACE /W4 /permissive- /fp:precise /utf-8)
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
find_package(Threads REQUIRED)
target_include_directories(ccgi_options INTERFACE include)
target_link_libraries(ccgi_options INTERFACE Threads::Threads)

include(FetchContent)
# Uses an installed nlohmann_json when there is one, otherwise downloads it.
FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
  GIT_SHALLOW TRUE
  FIND_PACKAGE_ARGS NAMES nlohmann_json
)
set(JSON_BuildTests OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(nlohmann_json)

add_library(ccgi)
add_library(ccgi::ccgi ALIAS ccgi)
target_link_libraries(ccgi PUBLIC ccgi_options)

if(CCGI_ENABLE_CUDA)
  enable_language(CUDA)
endif()
add_subdirectory(src)

add_executable(ccgi_main tools/ccgi_main.cpp)
set_target_properties(ccgi_main PROPERTIES OUTPUT_NAME ccgi)
target_link_libraries(ccgi_main PRIVATE ccgi::experiments)

add_executable(ccgi_eval tools/ccgi_eval.cpp)
target_link_libraries(ccgi_eval PRIVATE ccgi::evaluation)

add_executable(ccgi_tools tools/ccgi_tools.cpp)
target_link_libraries(ccgi_tools PRIVATE ccgi::conversion)

add_executable(ccgi_golden_export tools/golden_export.cpp)
target_link_libraries(ccgi_golden_export PRIVATE ccgi::experiments)

if(CCGI_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
