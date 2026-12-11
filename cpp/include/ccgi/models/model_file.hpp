#pragma once

// Saved models (Model.writeToDisk, Experiment.perform(Load)). A file holds
// the tag set, the words, the grammar and the distributions of a model in
// a format of this port (io/archive.hpp): files of the Java version cannot
// be read, nor the other way round.

#include <filesystem>
#include <memory>
#include <string_view>

#include "ccgi/grammar/grammar.hpp"
#include "ccgi/models/model.hpp"

namespace ccgi::models {

/// A new model of the kind an action names: ArgumentModel, HDPArgumentModel,
/// PCFGModel or AAAI12Model. Throws ModelError for anything else.
[[nodiscard]] std::unique_ptr<Model> make_model(std::string_view kind, grammar::Grammar& grammar);

/// `save_iterations`: how often the experiment has saved, this time included.
void save_model(const std::filesystem::path& file, const Model& model, int save_iterations);

struct LoadedModel {
  std::unique_ptr<Model> model;
  int save_iterations = 0;
};

/// Reads a model into the grammar, which is replaced, with its tag set and
/// word table, which are added to. Throws io::ArchiveError for a file that
/// is not a model of this version.
[[nodiscard]] LoadedModel load_model(const std::filesystem::path& file, grammar::Grammar& grammar);

}  // namespace ccgi::models
