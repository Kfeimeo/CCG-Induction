#include "ccgi/experiments/experiment.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <cmath>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

#include "ccgi/io/archive.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/models/model_file.hpp"
#include "ccgi/util/logger.hpp"
#include "golden.hpp"
#include "nlohmann/json.hpp"

namespace {

using namespace ccgi;

// A run on the example corpus in a folder of its own, removed at the end.
class Trial {
 public:
  explicit Trial(const std::string& name)
      : folder_(std::filesystem::temp_directory_path() / ("ccgi_experiment_" + name)) {
    std::filesystem::remove_all(folder_);
    std::filesystem::create_directories(folder_);
  }
  ~Trial() { std::filesystem::remove_all(folder_); }
  Trial(const Trial&) = delete;
  Trial& operator=(const Trial&) = delete;

  [[nodiscard]] const std::filesystem::path& folder() const noexcept { return folder_; }

  void perform(const std::string& regimen, const std::vector<std::string>& settings = {}) {
    const std::filesystem::path root = test::repo_root();
    std::vector<std::string> arguments{
        (root / "golden/configs/sample.properties").string(),
        "Folder=" + folder_.string(),
        "trainFile=" + (root / "src/main/resources/english.example").string(),
        "testFile=" + (root / "src/main/resources/english.example").string(),
        "TAGSET=" + (root / "src/main/resources/english.pos.map").string(),
        "maxItr=3",
        "printModelsVerbose=false",
        "trainingRegimen=" + regimen,
    };
    arguments.insert(arguments.end(), settings.begin(), settings.end());
    const config::Configuration configuration = config::Configuration::from_arguments(arguments);
    util::Logger logger(folder_ / "Output.log");
    logger.set_echo(false);
    experiments::Experiment experiment(configuration, logger);
    experiment.run();
    logger.close();
  }

  // The lines of a file of test parses. The variables of indexed categories
  // are numbered by a counter of the process: they are dropped.
  [[nodiscard]] std::vector<nlohmann::json> parses(const std::string& file) const {
    static const std::regex variable("_[0-9]+");
    std::vector<nlohmann::json> lines;
    io::LineReader reader(folder_ / file);
    std::string line;
    while (reader.next(line)) {
      lines.push_back(nlohmann::json::parse(std::regex_replace(line, variable, "")));
    }
    return lines;
  }

 private:
  std::filesystem::path folder_;
};

const char* const kTrain = "readTrainingFiles,HDPArgumentModel,I,I,B2Mod,IO,";

TEST(ExperimentTest, WritesTheParsesOfEverySentence) {
  Trial alone("alone");
  alone.perform(std::string(kTrain) + "Test,lexicalize,IO,Test", {"testK=3", "threadCount=1"});
  EXPECT_TRUE(std::filesystem::exists(alone.folder() / "Test.0.1.JSON.gz"));
  const std::vector<nlohmann::json> lines = alone.parses("Test.1.1.JSON.gz");
  // Every sentence of the file in order, parsed or not.
  ASSERT_EQ(lines.size(), 6u);
  int parsed = 0;
  for (const nlohmann::json& sentence : lines) {
    EXPECT_FALSE(sentence.at("words").empty());
    if (!sentence.contains("synPars")) {
      continue;
    }
    parsed += 1;
    const nlohmann::json& parses = sentence.at("synPars");
    EXPECT_EQ(parses.size(), 3u);
    EXPECT_GT(sentence.at("parses").get<double>(), 3);
    for (std::size_t k = 0; k < parses.size(); ++k) {
      EXPECT_LT(parses[k].at("score").get<double>(), 0);
      EXPECT_TRUE(parses[k].contains("synPar"));
      EXPECT_TRUE(parses[k].contains("depParse"));
      if (k > 0) {
        EXPECT_LE(parses[k].at("score").get<double>(), parses[k - 1].at("score").get<double>());
      }
    }
  }
  EXPECT_EQ(parsed, 4);

  // The same with several threads.
  Trial together("together");
  together.perform(std::string(kTrain) + "Test,lexicalize,IO,Test", {"testK=3", "threadCount=3"});
  EXPECT_EQ(together.parses("Test.0.1.JSON.gz"), alone.parses("Test.0.1.JSON.gz"));
  EXPECT_EQ(together.parses("Test.1.1.JSON.gz"), lines);
}

TEST(ExperimentTest, ASavedModelParsesAsTheOneInMemory) {
  Trial training("save");
  training.perform(std::string(kTrain) + "Save,Test,lexicalize,IO,Save,Test", {"testK=2"});
  ASSERT_TRUE(std::filesystem::exists(training.folder() / "Model1"));
  ASSERT_TRUE(std::filesystem::exists(training.folder() / "Model2"));

  // Nothing but the model: no corpus was read, no grammar induced.
  Trial first("load_first");
  first.perform("Load,Test", {"testK=2", "loadModelFile=" + (training.folder() / "Model1").string()});
  EXPECT_EQ(first.parses("Test.0.1.JSON.gz"), training.parses("Test.0.1.JSON.gz"));

  // The lexicalised model, and the count of saves goes on.
  Trial second("load_second");
  second.perform("Load,Test,Save", {"testK=2", "loadModelFile=" + (training.folder() / "Model2").string()});
  EXPECT_EQ(second.parses("Test.0.1.JSON.gz"), training.parses("Test.1.1.JSON.gz"));
  EXPECT_TRUE(std::filesystem::exists(second.folder() / "Model3"));
}

TEST(ExperimentTest, TrainingGoesOnWithALoadedModel) {
  Trial training("resume_save");
  training.perform(std::string(kTrain) + "Save");
  Trial resumed("resume");
  resumed.perform("readTrainingFiles,Load,B2Mod,IO,lexicalize,IO,Test",
                  {"loadModelFile=" + (training.folder() / "Model1").string()});
  int parsed = 0;
  for (const nlohmann::json& sentence : resumed.parses("Test.0.1.JSON.gz")) {
    parsed += sentence.contains("synPars");
  }
  EXPECT_EQ(parsed, 4);
}

TEST(ExperimentTest, LoadNeedsAModelOfThisProgram) {
  Trial run("load_errors");
  EXPECT_THROW(run.perform("Load", {"loadModelFile=" + (run.folder() / "nothing").string()}),
               experiments::ExperimentError);
  const std::filesystem::path other = run.folder() / "other";
  std::ofstream(other, std::ios::binary) << "this is not a model, whatever it is called";
  EXPECT_THROW(run.perform("Load", {"loadModelFile=" + other.string()}), io::ArchiveError);
}

// Tag induction: clusters as induced tags for every token, and a saved
// model that tags as the one in memory.
TEST(ExperimentTest, InducesTagsAndTagsWithASavedModel) {
  const std::vector<std::string> settings{"source=tagInduction", "NumClusters=3", "lexFreq=2", "threshold=0.001",
                                          "saveModelFile=Tagger"};
  Trial first("tagging");
  first.perform("InduceTags,Viterbi", settings);
  const std::vector<nlohmann::json> tagged = first.parses("tagged.json.gz");
  ASSERT_FALSE(tagged.empty());
  for (const nlohmann::json& sentence : tagged) {
    for (const nlohmann::json& word : sentence.at("words")) {
      const std::string cluster = word.at("cluster").get<std::string>();
      EXPECT_TRUE(cluster == "0" || cluster == "1" || cluster == "2") << cluster;
    }
  }
  ASSERT_TRUE(std::filesystem::exists(first.folder() / "Tagger1"));

  Trial second("tagging_again");
  std::vector<std::string> loading = settings;
  loading.push_back("loadModelFile=" + (first.folder() / "Tagger1").string());
  second.perform("Load,Viterbi", loading);
  EXPECT_EQ(second.parses("tagged.json.gz"), tagged);
}

TEST(Archive, ReadsWhatWasWritten) {
  const std::filesystem::path file = std::filesystem::temp_directory_path() / "ccgi_archive_test";
  {
    io::ArchiveWriter out(file);
    out.boolean(true);
    out.integer(-1234567890123456789);
    out.real(-0.0);
    out.real(0.1);
    out.text("caf\xC3\xA9\n");
    out.text("");
    out.size(7);
    out.close();
  }
  io::ArchiveReader in(file);
  EXPECT_TRUE(in.boolean());
  EXPECT_EQ(in.integer(), -1234567890123456789);
  EXPECT_TRUE(std::signbit(in.real()));
  EXPECT_EQ(in.real(), 0.1);
  EXPECT_EQ(in.text(), "caf\xC3\xA9\n");
  EXPECT_EQ(in.text(), "");
  EXPECT_EQ(in.size(), 7u);
  EXPECT_THROW(static_cast<void>(in.integer()), io::ArchiveError);
  std::filesystem::remove(file);
}

}  // namespace
