#pragma once
// A small parsed corpus for the tests of the models.
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "ccgi/grammar/grammar.hpp"
#include "ccgi/grammar/induction.hpp"
#include "ccgi/models/model.hpp"
#include "golden.hpp"

namespace ccgi::test {

// A few sentences over the English tag set, parsed after two rounds of induction.
struct Corpus {
  config::Configuration configuration;
  data::Tagset tagset;
  data::WordTable words;
  grammar::Grammar grammar{configuration, tagset, words};
  std::filesystem::path file;
  std::unique_ptr<data::Sentences> sentences;
  parser::Charts charts;
  int tokens = 0;
  int marks = 0;

  explicit Corpus(const std::string& name) {
    configuration.alpha_power = {100, 100, 100, 100};
    configuration.lex_freq = 2;
    tagset.read_tag_mapping(repo_root() / "src/main/resources/english.pos.map");
    file = std::filesystem::temp_directory_path() / ("ccgi_model_test_" + name + ".conll");
    const std::vector<std::vector<std::string>> text{
        {"the/DT", "dog/NN", "barked/VBD", "./."},
        {"dogs/NNS", "chase/VBP", "the/DT", "cat/NN", "./."},
        {"the/DT", "old/JJ", "dog/NN", "slept/VBD", "./."},
        {"the/DT", "cat/NN", "saw/VBD", "the/DT", "dog/NN", "./."},
    };
    std::ofstream out(file, std::ios::binary);
    for (const auto& sentence : text) {
      int position = 0;
      for (const std::string& token : sentence) {
        const std::size_t slash = token.rfind('/');
        const std::string tag = token.substr(slash + 1);
        out << ++position << '\t' << token.substr(0, slash) << "\t_\t" << tag << '\t' << tag << "\tX\t_\n";
      }
      out << '\n';
    }
    out.close();
    sentences = std::make_unique<data::Sentences>(data::ReadContext{configuration, tagset, words, &grammar}, 1, 20,
                                                  std::vector<std::string>{file.string()});
    sentences->load_into_memory();
    grammar::learn_frequent_words(grammar, *sentences);
  }
  ~Corpus() { std::filesystem::remove(file); }

  void induce() {
    grammar.init();
    const std::vector<data::Pos> tags = tagset.tags();
    for (int round = 0; round < 2; ++round) {
      grammar::collect_seeds(grammar);
      sentences->reset_index();
      while (const data::Sentence* sentence = sentences->next()) {
        grammar::induce_from_tags(grammar, *sentence, {tags.begin(), tags.end()});
      }
      grammar.incorporate_new_rules();
    }
  }

  void parse(models::Model& model, util::ThreadPool* pool = nullptr) {
    for (learning::Distribution* distribution : model.distributions()) {
      model.prior_counts.add_dist(*distribution);
    }
    charts = parser::parse_corpus(configuration, grammar, *sentences, config::Action::B1Mod, model, pool);
    tokens = marks = 0;
    for (const auto& chart : charts) {
      for (int i = 0; i < chart->length(); ++i) {
        (tagset.is_punctuation(chart->sentence().tag(i)) ? marks : tokens) += 1;
      }
    }
  }
};

}  // namespace ccgi::test
