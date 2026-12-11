// The small programs of the Java version:
//
//   ccgi_tools ConvertFromAUTO CONFIG [name=value ...]   AUTOFileToConvert=FILE ConvertAUTO=PARG|CONLL|TEX
//   ccgi_tools JSONFormat      AUTO|CONLL|NAACL FILE...
//   ccgi_tools ComputeLexicon  FILE
//   ccgi_tools FromModelAndCorpusToLexicon MODEL CORPUS [OUTPUT]
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "ccgi/tools/tools.hpp"

int main(int argc, char** argv) {
  const std::vector<std::string> all(argv + 1, argv + argc);
  if (all.empty()) {
    std::cerr << "ccgi_tools ConvertFromAUTO|JSONFormat|ComputeLexicon|FromModelAndCorpusToLexicon <arguments>\n";
    return 1;
  }
  const std::vector<std::string> args(all.begin() + 1, all.end());
  try {
    using namespace ccgi::tools;
    if (all[0] == "ConvertFromAUTO") {
      return convert_from_auto(args, std::cout, std::cerr);
    }
    if (all[0] == "JSONFormat") {
      return json_format(args, std::cout, std::cerr);
    }
    if (all[0] == "ComputeLexicon") {
      return compute_lexicon(args, std::cout, std::cerr);
    }
    if (all[0] == "FromModelAndCorpusToLexicon") {
      return model_and_corpus_to_lexicon(args, std::cout, std::cerr);
    }
    std::cerr << "No program " << all[0] << '\n';
    return 1;
  } catch (const std::exception& error) {
    std::cout.flush();
    std::cerr << "ccgi_tools: " << error.what() << '\n';
    return 2;
  }
}
