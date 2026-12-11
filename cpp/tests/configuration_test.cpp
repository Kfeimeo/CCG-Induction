#include "ccgi/config/configuration.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "ccgi/util/java_text.hpp"
#include "golden.hpp"

namespace {

using namespace ccgi;
using config::Action;
using config::Configuration;

std::filesystem::path write_temp(const std::string& name, const std::string& content) {
  const auto path = std::filesystem::temp_directory_path() / ("ccgi_configuration_test_" + name);
  std::ofstream(path, std::ios::binary) << content;
  return path;
}

TEST(Configuration, ReadsTheSampleConfiguration) {
  const Configuration c = Configuration::from_file(test::repo_root() / "config" / "sample-config.properties");
  EXPECT_EQ(c.test_files, std::vector<std::string>{"src/main/resources/english.example"});
  EXPECT_EQ(c.train_files, std::vector<std::string>{"src/main/resources/english.example"});
  EXPECT_EQ(c.normal_form, config::NormalForm::Full);
  EXPECT_EQ(c.source, config::Training::induction);
  EXPECT_EQ(c.threshold, 0.001);
  EXPECT_EQ(c.longest_sentence, 20);
  EXPECT_EQ(c.alpha_power, (std::vector<double>{1000, 1000, 1000, 1000, 1000}));
  EXPECT_EQ(c.training_regimen,
            (std::vector<Action>{Action::readTrainingFiles, Action::HDPArgumentModel, Action::I, Action::I,
                                 Action::B2Mod, Action::IO, Action::Test, Action::lexicalize, Action::IO,
                                 Action::Test}));
  EXPECT_FALSE(c.type_raising);
  EXPECT_TRUE(c.soft_bracket_constraints);
  EXPECT_EQ(c.api_key, "key.txt");
  EXPECT_EQ(c.thread_count, 2);
}

// Settings.properties as written by the Java run of each golden experiment.
class GoldenSettings : public testing::TestWithParam<const char*> {};

TEST_P(GoldenSettings, SettingsTextMatchesJava) {
  const std::string name = GetParam();
  const Configuration c = Configuration::from_file(test::repo_root() / "golden" / "configs" / (name + ".properties"));
  const auto expected = io::read_lines(test::golden_dir() / name / "Settings.properties");
  const auto actual = util::java_split(c.settings_text(), "\n");
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i].starts_with("Folder=")) {
      continue;  // the Java run wrote to a scratch folder
    }
    EXPECT_EQ(actual[i], expected[i]) << "line " << i + 1;
  }
}

INSTANTIATE_TEST_SUITE_P(Sets, GoldenSettings, testing::Values("sample", "tinystories60"));

TEST(Configuration, EveryRepositoryConfigurationParses) {
  // The configurations name their files (the manual lexicon is read at once) from the root of the repository.
  const std::filesystem::path before = std::filesystem::current_path();
  std::filesystem::current_path(test::repo_root());
  struct Back {
    std::filesystem::path to;
    ~Back() { std::filesystem::current_path(to); }
  } back{before};
  int count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(test::repo_root() / "config")) {
    if (entry.path().extension() == ".properties") {
      EXPECT_NO_THROW(Configuration::from_file(entry.path())) << entry.path();
      ++count;
    }
  }
  EXPECT_GE(count, 8);
}

TEST(Configuration, SyntaxDetails) {
  const auto file = write_temp("syntax.properties",
                               "# comment\n"
                               "\n"
                               "   # indented comment\n"
                               "THRESHOLD=0.5     # names ignore case\n"
                               "trainFile=[a.gz,b.gz]\n"
                               "trainingRegimen=[I, IO ,Test]\n"
                               "Folder=out/x=y\n"
                               "viterbi=TRUE\n"
                               "printModelsVerbose=false\n"
                               "noequalsign\n");
  const Configuration c = Configuration::from_file(file);
  EXPECT_EQ(c.threshold, 0.5);
  EXPECT_EQ(c.train_files, (std::vector<std::string>{"a.gz", "b.gz"}));
  EXPECT_EQ(c.training_regimen, (std::vector<Action>{Action::I, Action::IO, Action::Test}));
  EXPECT_EQ(c.folder, "out/x=y");
  EXPECT_TRUE(c.viterbi);
  EXPECT_FALSE(c.print_models_verbose);
  std::filesystem::remove(file);
}

TEST(Configuration, RejectsBadInput) {
  Configuration c;
  EXPECT_THROW(c.set("noSuchSetting", "1"), config::ConfigurationError);
  EXPECT_THROW(c.set("maxItr", "ten"), config::ConfigurationError);
  EXPECT_THROW(c.set("maxItr", " 10"), config::ConfigurationError);
  EXPECT_THROW(c.set("NF", "full"), config::ConfigurationError);
  EXPECT_THROW(c.set("trainingRegimen", "I,Bogus"), config::ConfigurationError);
  EXPECT_THROW(c.set("oneTokenRounds", "0"), config::ConfigurationError);
  EXPECT_THROW(c.set("cudaBatchSentences", "0"), config::ConfigurationError);
  EXPECT_THROW(Configuration::from_file("/no/such/file.properties"), config::ConfigurationError);
}

TEST(Configuration, SaysWhenThereIsNoFile) {
  try {
    Configuration::from_file("/no/such/file.properties");
    FAIL();
  } catch (const config::ConfigurationError& error) {
    EXPECT_STREQ(error.what(), "Config File not found!");
  }
}

TEST(Configuration, SeedsOfEnglishPhrases) {
  Configuration c;
  EXPECT_FALSE(c.english_np_seeds);
  EXPECT_FALSE(c.english_pp_seeds);
  c.set("englishNPSeeds", "true");
  EXPECT_TRUE(c.english_np_seeds);
  EXPECT_FALSE(c.english_pp_seeds);
  c.set("englishPhraseSeeds", "false");  // the old switch sets both
  c.set("englishPPSeeds", "true");
  EXPECT_FALSE(c.english_np_seeds);
  EXPECT_TRUE(c.english_pp_seeds);
  c.set("englishPhraseSeeds", "true");
  EXPECT_TRUE(c.english_np_seeds);
  const std::string settings = c.settings_text();
  EXPECT_NE(settings.find("englishNPSeeds=true"), std::string::npos);
  EXPECT_NE(settings.find("englishPPSeeds=true"), std::string::npos);
  EXPECT_EQ(settings.find("englishPhraseSeeds"), std::string::npos);
}

TEST(Configuration, ReadsAManualLexicon) {
  const auto lexicon = write_temp("manual.json", R"j({"The": ["NP/N"], "n't": ["(S\\NP)/(S\\NP)", "S/S"]})j");
  Configuration c;
  EXPECT_TRUE(c.manual_lexicon.empty());
  c.set("manualLexicon", " " + lexicon.string() + " ");
  ASSERT_EQ(c.manual_lexicon.size(), 2U);
  EXPECT_EQ(c.manual_lexicon.at("the"), std::vector<std::string>{"NP/N"});  // keys in lower case
  EXPECT_EQ(c.manual_lexicon.at("n't"), (std::vector<std::string>{"(S\\NP)/(S\\NP)", "S/S"}));
  c.set("manualLexicon", "");
  EXPECT_TRUE(c.manual_lexicon.empty());

  const Configuration repository = Configuration::from_file(test::repo_root() / "golden/configs/sample.properties");
  EXPECT_TRUE(repository.manual_lexicon.empty());

  EXPECT_THROW(c.set("manualLexicon", "/no/such/lexicon.json"), config::ConfigurationError);
  const auto empty = write_temp("manual_empty.json", R"({"the": []})");
  EXPECT_THROW(c.set("manualLexicon", empty.string()), config::ConfigurationError);
  const auto twice = write_temp("manual_twice.json", R"({"the": ["N/N"], "The": ["NP/N"]})");
  EXPECT_THROW(c.set("manualLexicon", twice.string()), config::ConfigurationError);
  const auto list = write_temp("manual_list.json", R"(["the"])");
  EXPECT_THROW(c.set("manualLexicon", list.string()), config::ConfigurationError);
  const auto broken = write_temp("manual_broken.json", "{\"the\": [");
  EXPECT_THROW(c.set("manualLexicon", broken.string()), config::ConfigurationError);
  for (const auto& file : {lexicon, empty, twice, list, broken}) {
    std::filesystem::remove(file);
  }
}

TEST(Configuration, CommandLineOverrides) {
  const auto file = write_temp("override.properties", "threadCount=4\nlongestSentence=10\n");
  const std::vector<std::string> arguments{file.string(), "longestSentence=15", "ioBackend=CUDA"};
  const Configuration c = Configuration::from_arguments(arguments);
  EXPECT_EQ(c.thread_count, 4);
  EXPECT_EQ(c.longest_sentence, 15);
  EXPECT_EQ(c.io_backend, config::IOBackend::cuda);
  std::filesystem::remove(file);
}

TEST(Configuration, DerivedValues) {
  Configuration c;
  EXPECT_NEAR(c.large_rule(), std::log(1 - std::exp(-25.0)), 1e-15);
  EXPECT_NEAR(c.soft_bracket_weighting_log(), std::log(0.9), 1e-15);
  EXPECT_NEAR(c.soft_bracket_weighting_penalty_log(), std::log(0.1), 1e-15);
  EXPECT_EQ(c.log_discount(), -std::numeric_limits<double>::infinity());
  EXPECT_GE(c.thread_count, 1);
}

TEST(Configuration, WritesSettingsFile) {
  Configuration c;
  const auto folder = std::filesystem::temp_directory_path() / "ccgi_configuration_test_folder";
  std::filesystem::create_directories(folder);
  c.folder = folder.string();
  c.write_settings();
  const auto lines = io::read_lines(folder / "Settings.properties");
  ASSERT_FALSE(lines.empty());
  EXPECT_TRUE(lines.front().starts_with("ignorePunctuation=false"));
  std::filesystem::remove_all(folder);
}

}  // namespace
