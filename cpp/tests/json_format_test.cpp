#include "ccgi/data/json_format.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include "golden.hpp"

namespace {

using namespace ccgi;
using data::JsonSentence;

TEST(JsonFormat, RoundTripAndCoNLLMatchJava) {
  const auto records = test::read_jsonl(test::golden_dir() / "static" / "json.jsonl.gz");
  std::vector<std::string> conll_expected;
  int roundtrips = 0;
  for (const auto& record : records) {
    if (record.at("kind") == "roundtrip") {
      JsonSentence sentence = JsonSentence::parse(record.at("in").get<std::string>());
      EXPECT_EQ(sentence.to_string(), record.at("out").get<std::string>());
      ++roundtrips;
    } else {
      conll_expected.push_back(record.at("out").get<std::string>());
    }
  }
  EXPECT_GT(roundtrips, 0);

  auto converted = JsonSentence::read_conll(test::repo_root() / "src/main/resources/english.example", true);
  ASSERT_EQ(converted.size(), conll_expected.size());
  for (std::size_t i = 0; i < converted.size(); ++i) {
    EXPECT_EQ(converted[i].to_string(), conll_expected[i]) << "sentence " << i;
  }
}

// Test parses written by the Java runs: reading and writing them again must
// reproduce every byte, including number formatting and member order.
TEST(JsonFormat, ReproducesJavaTestOutput) {
  int files = 0;
  int sentences = 0;
  int parsed = 0;  // sentences without a parse are written without "synPars"
  for (const char* set : {"sample", "tinystories60"}) {
    for (const auto& entry : std::filesystem::directory_iterator(test::golden_dir() / set / "run")) {
      if (entry.path().filename().string().find(".JSON.gz") == std::string::npos) {
        continue;
      }
      ++files;
      for (const std::string& line : io::read_lines(entry.path())) {
        JsonSentence sentence = JsonSentence::parse(line);
        EXPECT_EQ(sentence.to_string(), line) << entry.path();
        parsed += sentence.syn_pars && !sentence.syn_pars->empty() ? 1 : 0;
        ++sentences;
      }
    }
  }
  EXPECT_EQ(files, 3);
  EXPECT_GT(sentences, 60);
  EXPECT_GT(parsed, sentences / 2);
  EXPECT_LT(parsed, sentences);
}

TEST(JsonFormat, NumberWordsLoseTheirLemmaWhenWritten) {
  JsonSentence sentence = JsonSentence::parse(
      R"({"words":[{"word":"X","lemma":"7","pos":"CD","upos":"NUM"},{"word":"cats","lemma":"cat","pos":"NNS","upos":"NOUN"}]})");
  EXPECT_EQ(sentence.to_string(),
            R"({"words":[{"word":"7","pos":"CD","upos":"NUM"},{"word":"cats","lemma":"cat","pos":"NNS","upos":"NOUN"}],"parses":0.0})");
}

TEST(JsonFormat, OptionalMembers) {
  JsonSentence sentence = JsonSentence::parse(
      R"j({"unknown":1,"words":[{"word":"a","supertags":["N",null]}],"synPars":[{"synPar":"(x)","depParse":[{"category":"N/N","slot":1,"dependent":0,"head":1}],"conllParse":[null,{"index":2,"head":0,"label":"ROOT"}],"score":-1.5E-7}],"sentence":"a","parses":1.0E13,"answerSubset":["x"],"freeVarCount":2})j");
  EXPECT_EQ(sentence.free_var_count, 2);
  EXPECT_FALSE(sentence.bounded_var_count);
  EXPECT_EQ(sentence.syn_pars->at(0).conll_parse->at(1)->label, "ROOT");
  EXPECT_FALSE(sentence.syn_pars->at(0).conll_parse->at(0));
  EXPECT_EQ(sentence.to_string(),
            R"j({"words":[{"word":"a","supertags":["N",null]}],"synPars":[{"synPar":"(x)","depParse":[{"category":"N/N","slot":1,"dependent":0,"head":1}],"conllParse":[null,{"index":2,"head":0,"label":"ROOT"}],"score":-1.5E-7}],"sentence":"a","parses":1.0E13,"answerSubset":["x"],"freeVarCount":2})j");
}

TEST(JsonFormat, Queries) {
  JsonSentence sentence = JsonSentence::parse(
      R"({"entities":[{"index":1,"score":0.5,"entity":"m.7"}],"words":[{"word":"a","upos":"DET"},{"word":"b","upos":"NOUN"},{"word":".","upos":"."}]})");
  EXPECT_EQ(sentence.fbid_for_entity(1), "m.7");
  EXPECT_EQ(sentence.fbid_for_entity(0), "");
  EXPECT_EQ(sentence.length_no_punct(), 2);
  EXPECT_FALSE(sentence.empty());
  EXPECT_TRUE(JsonSentence::parse("{}").empty());
}

TEST(JsonFormat, RejectsInvalidJson) {
  EXPECT_THROW(JsonSentence::parse("{\"words\": ["), data::JsonError);
  EXPECT_THROW(JsonSentence::parse("[1,2]"), data::JsonError);
  EXPECT_THROW(JsonSentence::parse("{\"words\": 3}"), data::JsonError);
}

TEST(JsonFormat, CoNLLWithDependencies) {
  const auto file = std::filesystem::temp_directory_path() / "ccgi_json_format_test.conll";
  std::ofstream(file, std::ios::binary) << "1 Dogs dog NN NNS _ 2 SBJ\n2 bark bark VB VBP _ 0 ROOT\n\n"
                                           "1 Hi _ UH -1\n";
  const auto sentences = JsonSentence::read_conll(file, false);
  ASSERT_EQ(sentences.size(), 2u);
  const auto& deps = *sentences[0].syn_pars->at(0).conll_parse;
  ASSERT_EQ(deps.size(), 2u);
  EXPECT_EQ(*deps[0], (data::CoNLLDep{1, 2, "SBJ"}));
  EXPECT_EQ(*deps[1], (data::CoNLLDep{2, 0, "ROOT"}));
  EXPECT_EQ(sentences[0].words->at(0).upos, "O");
  EXPECT_EQ(sentences[1].words->at(0).upos, ".");
  EXPECT_FALSE(sentences[1].syn_pars);
  EXPECT_EQ(sentences[0].conll_string({*deps[0]}),
            "  1\tDogs      \tdog       \tNN   \tNNS  \tO    \t_\t2  \tSBJ\n");
  EXPECT_EQ(sentences[0].parg_string({data::PargDep{"N/N", 1, 0, 1, std::nullopt}}),
            "<s> 1\n 0\t 1\tN/N                 \t1 \tDogs      \tbark      \t    \n<\\s>");
  std::filesystem::remove(file);
}

}  // namespace
