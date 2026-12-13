function(ccgi_module name)
  set(target ccgi_${name})
  add_library(${target}_objects OBJECT ${ARGN})
  target_link_libraries(${target}_objects PRIVATE ccgi_options)
  if(BUILD_SHARED_LIBS)
    set_target_properties(${target}_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
  endif()

  add_library(${target} STATIC)
  add_library(ccgi::${name} ALIAS ${target})
  target_link_libraries(${target} PUBLIC ccgi_options PRIVATE ${target}_objects)
  target_link_libraries(ccgi PRIVATE ${target}_objects)
endfunction()

ccgi_module(core
  version.cpp
  io/archive.cpp
  io/text_file.cpp
  math/log.cpp
  util/hash.cpp
  util/java_report.cpp
  util/java_text.cpp
  util/logger.cpp
  util/thread_pool.cpp
)
target_compile_definitions(ccgi_core_objects PRIVATE CCGI_VERSION="${PROJECT_VERSION}")
target_link_libraries(ccgi_core_objects PUBLIC ZLIB::ZLIB)

ccgi_module(config config/configuration.cpp)
target_link_libraries(ccgi_config_objects PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(ccgi_config PUBLIC ccgi::core)

ccgi_module(ccg
  ccg/atoms.cpp
  ccg/category.cpp
  ccg/ccgcat.cpp
  ccg/dependencies.cpp
)
target_link_libraries(ccgi_ccg PUBLIC ccgi::config)

ccgi_module(data
  data/auto_format.cpp
  data/json_format.cpp
  data/sentence.cpp
  data/sentences.cpp
  data/tagset.cpp
  data/word_table.cpp
)
target_link_libraries(ccgi_data_objects PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(ccgi_data PUBLIC ccgi::config)

ccgi_module(grammar
  grammar/combinator.cpp
  grammar/grammar.cpp
  grammar/grammar_io.cpp
  grammar/induction.cpp
  grammar/normal_form.cpp
  grammar/rule.cpp
)
target_link_libraries(ccgi_grammar PUBLIC ccgi::ccg ccgi::data)

ccgi_module(parser
  parser/chart.cpp
  parser/dependencies.cpp
  parser/induction_parser.cpp
  parser/tree.cpp
)
target_link_libraries(ccgi_parser PUBLIC ccgi::grammar)
if(CCGI_ENABLE_MODULES)
  target_sources(ccgi_parser_objects PUBLIC FILE_SET CXX_MODULES FILES parser/ccgi.parser.cppm)
  set_source_files_properties(parser/chart.cpp parser/induction_parser.cpp
    PROPERTIES CXX_SCAN_FOR_MODULES ON COMPILE_DEFINITIONS CCGI_ENABLE_MODULES)
  target_link_libraries(ccgi_parser INTERFACE ccgi_parser_objects)
  target_link_libraries(ccgi INTERFACE ccgi_parser_objects)
endif()

ccgi_module(learning learning/distribution.cpp learning/distribution_print.cpp)
target_link_libraries(ccgi_learning PUBLIC ccgi::config)

ccgi_module(hmm hmm/bigram_model.cpp)
target_link_libraries(ccgi_hmm PUBLIC ccgi::grammar ccgi::learning)

ccgi_module(models
  models/argument_model.cpp
  models/hdp_argument_model.cpp
  models/k_best.cpp
  models/model.cpp
  models/model_file.cpp
  models/pcfg_model.cpp
  cuda/backend_reference.cpp
  cuda/backend_threads.cpp
  cuda/forest_encoder.cpp
  cuda/inside_outside.cpp
)
target_link_libraries(ccgi_models PUBLIC ccgi::parser ccgi::learning)
if(CCGI_ENABLE_CUDA)
  add_subdirectory(cuda)
endif()

ccgi_module(experiments experiments/experiment.cpp)
target_link_libraries(ccgi_experiments PUBLIC ccgi::models PRIVATE ccgi::hmm)

ccgi_module(evaluation
  evaluation/dependency_evaluation.cpp
  evaluation/graph.cpp
  evaluation/metrics.cpp
  evaluation/programs.cpp
)
target_link_libraries(ccgi_evaluation PUBLIC ccgi::ccg PRIVATE ccgi::data)

ccgi_module(conversion tools/tools.cpp)
target_link_libraries(ccgi_conversion PUBLIC ccgi::parser)
