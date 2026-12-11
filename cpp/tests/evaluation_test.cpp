#include "ccgi/evaluation/evaluation.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/evaluation/detail.hpp"
#include "ccgi/util/java_text.hpp"
#include "golden.hpp"

namespace {

using namespace ccgi;

std::string contents(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// The working directory of the process for the length of a test: the cases
// name their files from the root of the repository.
class WorkingDirectory {
 public:
  explicit WorkingDirectory(const std::filesystem::path& folder) : before_(std::filesystem::current_path()) {
    std::filesystem::current_path(folder);
  }
  ~WorkingDirectory() { std::filesystem::current_path(before_); }
  WorkingDirectory(const WorkingDirectory&) = delete;
  WorkingDirectory& operator=(const WorkingDirectory&) = delete;

 private:
  std::filesystem::path before_;
};

// Every case of golden/eval_cases.txt prints what the Java program prints.
TEST(EvaluationTest, PrintsWhatJavaPrints) {
  const std::filesystem::path root = test::repo_root();
  const WorkingDirectory in_root(root);
  std::ifstream cases(root / "golden/eval_cases.txt");
  ASSERT_TRUE(cases.good());
  int count = 0;
  for (std::string line; std::getline(cases, line);) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::vector<std::string> fields = util::java_split_whitespace(line);
    ASSERT_GE(fields.size(), 3U) << line;
    const std::string name = fields[0];
    const std::string program = fields[1];
    const std::vector<std::string> arguments(fields.begin() + 2, fields.end());
    std::ostringstream out;
    std::ostringstream err;
    try {
      if (program == "PARGDependencies") {
        evaluation::parg_dependencies(arguments, out, err);
      } else if (program == "CoNLLDependencies") {
        evaluation::conll_dependencies(arguments, out, err);
      } else if (program == "SupertagAccuracy") {
        evaluation::supertag_accuracy(arguments, out, err);
      } else if (program == "TagEvaluator") {
        evaluation::tag_evaluator(arguments, out, err);
      } else {
        FAIL() << "No program " << program;
      }
    } catch (const evaluation::EvaluationError&) {
      // Java ends with an exception there too; what was printed counts.
    }
    EXPECT_EQ(out.str(), contents(root / "golden/reference/eval" / (name + ".txt"))) << name;
    ++count;
  }
  EXPECT_GT(count, 20);
}

TEST(EvaluationTest, FormatsNumbersAsJava) {
  using evaluation::detail::fixed;
  EXPECT_EQ(fixed(0.125, 2), "0.13");  // half up, where C rounds to even
  EXPECT_EQ(fixed(1.005, 2), "1.01");  // on the shortest digits, not the binary value
  EXPECT_EQ(fixed(2.5, 0), "3");
  EXPECT_EQ(fixed(99.999, 2), "100.00");
  EXPECT_EQ(fixed(0.0, 2), "0.00");
  EXPECT_EQ(fixed(0.004, 2), "0.00");
  EXPECT_EQ(fixed(0.005, 2), "0.01");
  EXPECT_EQ(fixed(0.0004, 2), "0.00");
  EXPECT_EQ(fixed(-1.25, 1), "-1.3");
  EXPECT_EQ(fixed(66.66666666666667, 2), "66.67");
  EXPECT_EQ(fixed(32900.0, 2), "32900.00");
  EXPECT_EQ(fixed(1e-7, 5), "0.00000");
  EXPECT_EQ(fixed(123456789.0, 0), "123456789");
  EXPECT_EQ(evaluation::detail::fixed_right(5.0, 7, 0), "      5");
  EXPECT_EQ(evaluation::detail::fixed_left(5.0, 7, 2), "5.00   ");
}

TEST(EvaluationTest, OrdersKeysAsAJavaHashMap) {
  evaluation::detail::JavaMap<int> map;
  for (const char* key : {"N/N 1", "S\\N 1", "(S\\N)/N 2", "(S\\N)/N 1", "N\\N 1", "S/S 1"}) {
    map[key] += 1;
  }
  // HashMap<String, Integer> of Java, filled in that order
  const std::vector<std::string> expected{"S/S 1", "N\\N 1", "S\\N 1", "(S\\N)/N 1", "N/N 1", "(S\\N)/N 2"};
  EXPECT_EQ(map.keys(), expected);
}

TEST(EvaluationTest, MatchesEdgesAsTheModeSays) {
  ccg::Atoms atoms;
  evaluation::Graph gold(3);
  gold.add_edge(0, 1, "(S[dcl]\\NP)/NP", 1, evaluation::EdgeType::PARG);
  const evaluation::Edge same{0, 1, 1, "(S\\N)/N"};
  const evaluation::Edge turned{1, 0, 1, "(S\\N)/N"};
  const evaluation::Edge other{0, 1, 2, "(S\\N)/N"};
  using evaluation::EdgeType;
  using evaluation::EvalMode;
  EXPECT_NE(gold.contains(turned, EvalMode::Undirected, EdgeType::PARG, false, atoms), nullptr);
  EXPECT_EQ(gold.contains(turned, EvalMode::Directed, EdgeType::PARG, false, atoms), nullptr);
  EXPECT_NE(gold.contains(same, EvalMode::NoFeatures, EdgeType::PARG, false, atoms), nullptr);
  EXPECT_EQ(gold.contains(same, EvalMode::Labeled, EdgeType::PARG, false, atoms), nullptr);
  EXPECT_EQ(gold.contains(other, EvalMode::NoFeatures, EdgeType::PARG, false, atoms), nullptr);
  // conj edges of C&C are no dependencies
  gold.add_edge(1, 2, "conj", 1, EdgeType::CANDC);
  EXPECT_EQ(gold.edges.size(), 1U);
}

TEST(EvaluationTest, NeedsASystemFile) {
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(evaluation::parg_dependencies(std::vector<std::string>{"gold=x", "-q"}, out, err), 1);
  EXPECT_NE(out.str().find("system=<system file>"), std::string::npos);
  EXPECT_NE(err.str().find("Ignoring unknown argument: -q"), std::string::npos);
}

}  // namespace
