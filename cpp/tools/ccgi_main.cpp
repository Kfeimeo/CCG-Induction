// Trains and tests as a configuration file says (CCGInduction.Main):
//
//   ccgi CONFIG [name=value ...]
//
// Output goes to the folder the configuration names.
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/experiments/experiment.hpp"
#include "ccgi/util/logger.hpp"

int main(int argc, char** argv) {
  using namespace ccgi;
  if (argc < 2) {
    std::cerr << "For training a parser: ccgi config.txt [name=value ...]\n";
    return 1;
  }
  try {
    const config::Configuration configuration =
        config::Configuration::from_arguments(std::vector<std::string>(argv + 1, argv + argc));
    std::filesystem::create_directories(configuration.folder);
    util::Logger logger(std::filesystem::path(configuration.folder) / "Output.log");
    try {
      logger.log(configuration.settings_text());
      experiments::Experiment experiment(configuration, logger);
      experiment.run();
    } catch (const std::exception& error) {
      logger.logln(error.what());
      logger.close();
      std::cerr << "ccgi: " << error.what() << "\n";
      return 1;
    }
    logger.close();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ccgi: " << error.what() << "\n";
    return 1;
  }
}
