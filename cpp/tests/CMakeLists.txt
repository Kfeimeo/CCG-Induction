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
  data_test.cpp
  golden_data_test.cpp
  grammar_test.cpp
  java_text_test.cpp
  json_format_test.cpp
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
target_link_libraries(ccgi_tests PRIVATE ccgi::ccgi GTest::gtest_main nlohmann_json::nlohmann_json)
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
endif()
