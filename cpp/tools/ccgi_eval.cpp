// The evaluation programs of the Java version:
//
//   ccgi_eval PARGDependencies  gold=FILE system=FILE [-v -vl -vdl -o -m=MODE -l=N -systFeats]
//   ccgi_eval CoNLLDependencies gold=FILE system=FILE [-o -m=Undirected|Directed|All -l=N]
//   ccgi_eval SupertagAccuracy  gold=FILE system=FILE [-v -o -confusion -removePunct -l=N]
//   ccgi_eval TagEvaluator      system=FILE [-removePunct]
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "ccgi/evaluation/evaluation.hpp"

int main(int argc, char** argv) {
  const std::vector<std::string> all(argv + 1, argv + argc);
  if (all.empty()) {
    std::cerr << "ccgi_eval PARGDependencies|CoNLLDependencies|SupertagAccuracy|TagEvaluator "
                 "gold=<gold file> system=<system file> [-v -o -m=<mode> ...]\n";
    return 1;
  }
  const std::vector<std::string> args(all.begin() + 1, all.end());
  try {
    using namespace ccgi::evaluation;
    if (all[0] == "PARGDependencies") {
      return parg_dependencies(args, std::cout, std::cerr);
    }
    if (all[0] == "CoNLLDependencies") {
      return conll_dependencies(args, std::cout, std::cerr);
    }
    if (all[0] == "SupertagAccuracy") {
      return supertag_accuracy(args, std::cout, std::cerr);
    }
    if (all[0] == "TagEvaluator") {
      return tag_evaluator(args, std::cout, std::cerr);
    }
    std::cerr << "No evaluation " << all[0] << '\n';
    return 1;
  } catch (const std::exception& error) {
    std::cout.flush();
    std::cerr << error.what() << '\n';
    return 2;
  }
}
