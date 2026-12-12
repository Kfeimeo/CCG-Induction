include(FetchContent)
# Uses an installed GoogleTest when there is one, otherwise downloads it.
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
  GIT_SHALLOW TRUE
  FIND_PACKAGE_ARGS NAMES GTest
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_executable(ccgi_tests
  category_test.cpp
  ccgcat_test.cpp
  configuration_test.cpp
  cuda_test.cpp
  data_test.cpp
  evaluation_test.cpp
  tools_test.cpp
  experiment_test.cpp
  golden_data_test.cpp
  grammar_test.cpp
  java_text_test.cpp
  json_format_test.cpp
  k_best_test.cpp
  learning_test.cpp
  logger_test.cpp
  math_test.cpp
  model_test.cpp
  normal_form_test.cpp
  parser_test.cpp
  text_file_test.cpp
  thread_pool_test.cpp
  tree_test.cpp
  version_test.cpp
)
if(NOT CCGI_ENABLE_CUDA)
  # Without a GPU the backend on top of cuda_io.h is tested against an
  # implementation of that interface on the CPU.
  target_sources(ccgi_tests PRIVATE ../src/cuda/cuda_io_backend.cpp fake_cuda_io.cpp)
  target_include_directories(ccgi_tests PRIVATE ../src/cuda)
  target_compile_definitions(ccgi_tests PRIVATE CCGI_TEST_FAKE_CUDA)
endif()
target_link_libraries(ccgi_tests PRIVATE ccgi::ccgi GTest::gtest_main nlohmann_json::nlohmann_json ZLIB::ZLIB)
if(CCGI_ENABLE_MODULES)
  target_compile_definitions(ccgi_tests PRIVATE CCGI_ENABLE_MODULES)
  set_source_files_properties(parser_test.cpp PROPERTIES CXX_SCAN_FOR_MODULES ON)
endif()
get_filename_component(CCGI_REPO_ROOT "${PROJECT_SOURCE_DIR}/.." ABSOLUTE)
target_compile_definitions(ccgi_tests PRIVATE CCGI_REPO_ROOT="${CCGI_REPO_ROOT}")
# Java reference data the port is validated against (see golden/README.md).
get_filename_component(CCGI_GOLDEN_DIR "${PROJECT_SOURCE_DIR}/../golden/reference" ABSOLUTE)
target_compile_definitions(ccgi_tests PRIVATE CCGI_GOLDEN_DIR="${CCGI_GOLDEN_DIR}")
gtest_discover_tests(ccgi_tests DISCOVERY_MODE PRE_TEST)

# End to end: export with the port, compare with the Java reference data.
find_package(Python3 COMPONENTS Interpreter)
find_program(CCGI_BASH bash)
if(Python3_FOUND AND CCGI_BASH)
  add_test(NAME golden.compare
           COMMAND ${CCGI_BASH} ${CCGI_REPO_ROOT}/golden/check_cpp.sh $<TARGET_FILE:ccgi_golden_export>)
  # The same with inside-outside as Java does it, a walk over each chart (ioBackend=recursive).
  add_test(NAME golden.compare.recursive
           COMMAND ${CCGI_BASH} ${CCGI_REPO_ROOT}/golden/check_cpp.sh $<TARGET_FILE:ccgi_golden_export>)
  set_tests_properties(golden.compare.recursive PROPERTIES ENVIRONMENT "CCGI_EXPORT_IO_BACKEND=recursive")
endif()
