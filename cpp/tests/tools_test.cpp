#include "ccgi/tools/tools.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ccgi/data/json_format.hpp"
#include "ccgi/io/text_file.hpp"
#include "golden.hpp"

namespace {

using namespace ccgi;

std::string contents(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  EXPECT_TRUE(in.good()) << file;
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

std::string lines(const std::filesystem::path& file) {
  std::string text;
  for (const std::string& line : io::read_lines(file)) {
    text += line + "\n";
  }
  return text;
}

// An empty folder of its own for the files a test writes.
std::filesystem::path scratch(const std::string& name) {
  const std::filesystem::path folder = std::filesystem::temp_directory_path() / ("ccgi_tools_test_" + name);
  std::filesystem::remove_all(folder);
  std::filesystem::create_directories(folder);
  return folder;
}

const std::filesystem::path reference = test::golden_dir() / "tools";

// Runs ConvertFromAUTO on a copy of the file and returns what it wrote.
std::string convert(const std::string& name, const std::filesystem::path& source, const std::string& extension,
                    const std::vector<std::string>& settings) {
  const std::filesystem::path folder = scratch(name);
  std::filesystem::copy_file(source, folder / "in.auto");
  std::vector<std::string> arguments{(folder / "c.properties").string()};
  {
    std::ofstream config(arguments[0]);
    config << "TAGSET=" << (test::repo_root() / "src/main/resources/english.pos.map").string() << "\n"
           << "AUTOFileToConvert=" << (folder / "in.auto").string() << "\n"
           << "Folder=" << (folder / "run").string() << "\n";
  }
  arguments.insert(arguments.end(), settings.begin(), settings.end());
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::convert_from_auto(arguments, out, err), 0);
  const std::string written = (folder / ("in.auto." + extension)).string();
  // After a dot for every hundred derivations.
  EXPECT_EQ(out.str().substr(out.str().find_first_not_of('.')),
            "Converted " + (folder / "in.auto").string() + "\tto\t" + written + "\n");
  return contents(written);
}

TEST(ConvertFromAUTO, WritesTheDependenciesJavaWrites) {
  const std::filesystem::path source = test::repo_root() / "golden/data/tools/system.auto";
  EXPECT_EQ(convert("parg", source, "parg", {"ConvertAUTO=PARG"}), contents(reference / "system.parg"));
  EXPECT_EQ(convert("conll", source, "conll", {"ConvertAUTO=CONLL"}), contents(reference / "system.conll"));
}

TEST(ConvertFromAUTO, WritesTheSlidesJavaWrites) {
  const std::filesystem::path source = test::repo_root() / "golden/data/tools/system.auto";
  EXPECT_EQ(convert("tex", source, "tex", {}), contents(reference / "system.tex"));  // TEX is the default
  EXPECT_EQ(convert("chinese", source, "tex", {"ConvertAUTO=TEX", "TEX_LANGUAGE=chinese"}),
            contents(reference / "system_chinese.tex"));
  // Type raising, coordination, composition: rows are repeated for unary rules.
  EXPECT_EQ(convert("trees", test::repo_root() / "golden/data/trees.auto", "tex", {"ConvertAUTO=TEX"}),
            contents(reference / "trees.tex"));
}

TEST(ConvertFromAUTO, PutsTheFormatBeforeGz) {
  const std::filesystem::path folder = scratch("gz");
  {
    io::TextWriter packed(folder / "in.auto.gz");
    packed.write("ID=1\n(<T S 1 2> (<L N NNP NNP Tim N>) (<L S\\N VBD VBD slept S\\N>))\n");
    packed.close();
  }
  std::ostringstream out;
  std::ostringstream err;
  tools::convert_from_auto({(test::repo_root() / "golden/configs/sample.properties").string(),
                            "TAGSET=" + (test::repo_root() / "src/main/resources/english.pos.map").string(),
                            "AUTOFileToConvert=" + (folder / "in.auto.gz").string(), "ConvertAUTO=PARG",
                            "Folder=" + (folder / "run").string()},
                           out, err);
  const std::vector<std::string> written = io::read_lines(folder / "in.auto.parg.gz");
  ASSERT_EQ(written.size(), 3U);
  EXPECT_EQ(written[0], "<s> 1");
  EXPECT_EQ(written[2], "<\\s>");
}

TEST(ConvertFromAUTO, SaysWhatItNeeds) {
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::convert_from_auto({}, out, err), 0);
  EXPECT_NE(out.str().find("AUTOFileToConvert=<FileOfStrings>"), std::string::npos);
  const std::string config = (test::repo_root() / "golden/configs/sample.properties").string();
  EXPECT_THROW(tools::convert_from_auto({config}, out, err), std::runtime_error);
}

TEST(TeX, EscapesWhatTeXWouldRead) {
  EXPECT_EQ(tools::tex_escape(""), "");
  EXPECT_EQ(tools::tex_escape("50%_of $5 & #1^2"), "50\\%\\_of \\$5 \\& \\#1caret2");
  EXPECT_EQ(tools::tex_escape("{x}"), "\\$\\{\\$x\\$\\}\\$");
}

// Runs JSONFormat on a copy of the file and returns the lines it wrote.
std::string to_json(const std::string& name, const std::string& format, const std::filesystem::path& source) {
  const std::filesystem::path folder = scratch(name);
  std::filesystem::copy_file(source, folder / "in");
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::json_format({format, (folder / "in").string()}, out, err), 0);
  EXPECT_TRUE(out.str().starts_with("Converting: " + (folder / "in").string() + "\t\t")) << out.str();
  EXPECT_TRUE(out.str().ends_with(" sentences\n")) << out.str();
  return lines(folder / "in.json.gz");
}

TEST(JSONFormat, WritesTheSentencesJavaWrites) {
  const std::filesystem::path data = test::repo_root() / "golden/data";
  EXPECT_EQ(to_json("auto", "AUTO", data / "eval/gold.auto"), contents(reference / "gold_auto.json"));
  EXPECT_EQ(to_json("conll", "NAACL", data / "eval/gold.conll"), contents(reference / "gold_conll.json"));
  EXPECT_EQ(to_json("naacl", "NAACL", data / "tinystories60.naacl"), contents(reference / "tinystories60.json"));
}

TEST(JSONFormat, NamesTheFileUpToGz) {
  const std::filesystem::path folder = scratch("json_gz");
  {
    io::TextWriter packed(folder / "small.conll.gz");
    // No empty line at the end: with one, Java (and the port) add the last sentence twice.
    packed.write("1\tTim\ttim\tNN\tNNP\n2\tslept\tsleep\tVB\t-1\n");
    packed.close();
  }
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::json_format({"CONLL", (folder / "small.conll.gz").string()}, out, err), 0);
  EXPECT_TRUE(out.str().ends_with("\t\t1 sentences\n"));
  const std::vector<data::JsonSentence> read = data::JsonSentence::read_json(folder / "small.conll.json.gz");
  ASSERT_EQ(read.size(), 1U);
  ASSERT_EQ(read[0].words->size(), 2U);
  EXPECT_EQ(read[0].words->at(0).upos, "O");
  EXPECT_EQ(read[0].words->at(1).upos, ".");  // a tag of -1 is punctuation
  EXPECT_EQ(read[0].words->at(1).lemma, "sleep");
}

TEST(JSONFormat, KnowsItsFormats) {
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::json_format({"AUTO"}, out, err), 0);
  EXPECT_EQ(out.str(), "Please provide input format:  AUTO, CONLL, NAACL\n"
                       "Please provide input format a list of files\n");
  EXPECT_EQ(tools::json_format({"PARG", "x"}, out, err), 0);
  EXPECT_EQ(err.str(), "PARG is not currently supported\n");
  EXPECT_THROW(tools::json_format({"XML", "x"}, out, err), std::invalid_argument);
}

// The lexicon as a map: tag -> (its line, the lines of its categories in any order).
std::map<std::string, std::vector<std::string>> blocks(const std::string& text) {
  std::map<std::string, std::vector<std::string>> result;
  std::istringstream in(text);
  std::string tag;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line.starts_with("---") || line.starts_with("###")) {
      continue;
    }
    if (line.front() != ' ') {
      tag = line;
      result[tag];
    } else {
      result[tag].push_back(line);
    }
  }
  for (auto& [key, categories] : result) {
    std::sort(categories.begin(), categories.end());
  }
  return result;
}

TEST(ComputeLexicon, CountsWhatJavaCounts) {
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::compute_lexicon({(test::repo_root() / "golden/data/eval/system.JSON.gz").string()}, out, err), 0);
  // Java lists equal counts in an order that changes from run to run.
  const std::string expected = contents(reference / "lexicon.txt");
  const std::string printed = out.str();
  EXPECT_EQ(blocks(printed), blocks(expected));
  EXPECT_EQ(std::count(printed.begin(), printed.end(), '\n'),
            std::count(expected.begin(), expected.end(), '\n'));
}

TEST(ComputeLexicon, PrintsTagsAndCategoriesByFrequency) {
  const std::filesystem::path folder = scratch("lexicon");
  const std::string a = R"((<T S 1 2> (<L N NNP NNP Tim N>) (<L S\\N VBD VBD slept S\\N>)))";
  const std::string b = R"((<T S 1 2> (<L N/N NNP NNP Tim N>) (<L S\\N VBD VBD slept S\\N>)))";
  {
    std::ofstream file(folder / "parses.json");
    file << R"({"synPars":[{"synPar":")" << a << R"("},{"synPar":")" << a << R"("},{"synPar":")" << b << "\"}]}\n";
    file << "{\"words\":[]}\n";  // not parsed
    file << "no JSON\n";
    file << "x Valid Gold Parses:{\"goldSynPars\":[{\"synPar\":\"" << b << "\",\"score\":2.0}]}\n";
  }
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::compute_lexicon({(folder / "parses.json").string()}, out, err), 0);
  const std::string rule = "---------------------------------------\n";
  EXPECT_EQ(out.str(), "NNP_Tim                5         \n"
                       "        N/N                     3             0.60000\n"
                       "        N                       2             0.40000\n" +
                           rule + rule + rule +
                           "\n"
                           "##########  ########## 25% ########## ##########\n\n"
                           "VBD_slept              5         \n"
                           "        S\\N                     5             1.00000\n" +
                           rule + rule + rule +
                           "\n"
                           "##########  ########## 50% ########## ##########\n\n"
                           "##########  ########## 75% ########## ##########\n\n");
  EXPECT_EQ(tools::compute_lexicon({}, out, err), 1);
}

TEST(FromModelAndCorpusToLexicon, WritesTheLexiconJavaWrites) {
  const std::filesystem::path folder = scratch("new_lexicon");
  const std::filesystem::path data = test::repo_root() / "golden/data";
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::model_and_corpus_to_lexicon({(data / "tools/word_categories.txt").string(),
                                                (data / "eval/tagged.JSON.gz").string(),
                                                (folder / "lexicon.txt.gz").string()},
                                               out, err),
            0);
  EXPECT_EQ(out.str(), contents(reference / "new_lexicon.out.txt"));
  EXPECT_EQ(lines(folder / "lexicon.txt.gz"), contents(reference / "new_lexicon.txt"));
}

TEST(FromModelAndCorpusToLexicon, WeighsCategoriesByTheTokensOfACluster) {
  const std::filesystem::path folder = scratch("new_lexicon_small");
  {
    std::ofstream model(folder / "model.txt");
    model << "a header of the model\n"
          << "p P:N | given w:Dog 1.0\n"
          << "p P:(S\\N)/N | given w:saw 0.75\n"
          << "p P:N | given w:saw 0.25\n"
          << "p P:conj | given w:and 1.0\n";
    std::ofstream corpus(folder / "corpus.json");
    corpus << R"({"words":[{"word":"dog","cluster":"7"},{"word":"saw","cluster":"8"},{"word":"dog","cluster":"7"}]})"
           << "\n"
           << R"({"words":[{"word":"Saw","cluster":"7"},{"word":"and","cluster":"9"},{"word":"cat","cluster":"7"}]})"
           << "\n";
  }
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(tools::model_and_corpus_to_lexicon({(folder / "model.txt").string(), (folder / "corpus.json").string(),
                                                (folder / "out.txt").string()},
                                               out, err),
            0);
  // "saw" belongs to the cluster of its first token, with both of its tokens; "cat" is unknown.
  EXPECT_EQ(contents(folder / "out.txt"), "1  1.000000     N                       7    \n"
                                          "1  0.750000     (S\\N)/N                 8    \n"
                                          "1  0.250000     N                       8    \n"
                                          "1  1.000000     conj                    9    \n");
  EXPECT_EQ(out.str(), "7      noun  \n8      noun  verb top\n9        \n0 / 3\n");
  EXPECT_EQ(tools::model_and_corpus_to_lexicon({"model"}, out, err), 1);
}

}  // namespace
