#pragma once

// The small command-line programs of the Java version:
//
//   ConvertFromAUTO (CCGInduction.ccg.ConvertFromAUTO): derivations in AUTO
//     format to dependencies or to TeX slides (Chart.buildTeX),
//   JSONFormat (CCGInduction.data.JSON.JSONFormat.main): AUTO, CoNLL and
//     NAACL files to the JSON sentence format,
//   ComputeLexicon (CCGInduction.utils.ComputeLexicon): the categories of
//     every tag and word in parsed JSON sentences, by frequency.
//   FromModelAndCorpusToLexicon (CCGInduction.utils): a weighted lexicon
//     for the clusters of a corpus from p(category | word).
//
// Each takes the arguments of the program and returns its exit code.

#include <ostream>
#include <string>
#include <vector>

#include "ccgi/data/sentence.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/parser/tree.hpp"

namespace ccgi::tools {

/// Logger.escape_chars: what TeX would take for a command is escaped ("^"
/// becomes the word caret).
[[nodiscard]] std::string tex_escape(std::string_view text);

/// A Beamer frame with the derivation drawn by the macros of ccg.sty.
[[nodiscard]] std::string tex_frame(const parser::Tree& tree, const data::Sentence& sentence,
                                    const grammar::Grammar& grammar);
/// What comes before the first frame and after the last.
[[nodiscard]] std::string tex_header(const config::Configuration& configuration);
[[nodiscard]] std::string tex_footer();

/// arguments: CONFIG [name=value ...] with AUTOFileToConvert and ConvertAUTO.
/// Writes FILE.parg, FILE.conll or FILE.tex (before ".gz" if the name has it).
int convert_from_auto(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err);

/// arguments: AUTO|CONLL|NAACL FILE... Writes FILE.json.gz for each.
int json_format(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err);

/// arguments: FILE, JSON sentences with parses (or lines of a log with
/// "Valid Gold Parses:" before the JSON). Prints the lexicon.
int compute_lexicon(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err);

/// arguments: MODEL CORPUS [OUTPUT]. The model has lines of six fields
/// (_ P:category _ _ w:word probability), the corpus JSON sentences whose
/// words have clusters. Writes OUTPUT (NewLexicon.txt.gz), the lines of a
/// weighted lexicon, and prints which clusters hold nouns and verbs.
int model_and_corpus_to_lexicon(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err);

}  // namespace ccgi::tools
