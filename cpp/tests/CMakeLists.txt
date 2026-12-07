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
  version_test.cpp
  text_file_test.cpp
  golden_data_test.cpp
)
target_link_libraries(ccgi_tests PRIVATE ccgi::ccgi GTest::gtest_main)
# Java reference data the port is validated against (see golden/README.md).
get_filename_component(CCGI_GOLDEN_DIR "${PROJECT_SOURCE_DIR}/../golden/reference" ABSOLUTE)
target_compile_definitions(ccgi_tests PRIVATE CCGI_GOLDEN_DIR="${CCGI_GOLDEN_DIR}")
gtest_discover_tests(ccgi_tests DISCOVERY_MODE PRE_TEST)
