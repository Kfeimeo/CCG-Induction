#include "ccgi/models/model_file.hpp"

#include <string>
#include <vector>

#include "ccgi/io/archive.hpp"
#include "ccgi/models/argument_model.hpp"
#include "ccgi/models/hdp_argument_model.hpp"
#include "ccgi/models/pcfg_model.hpp"

namespace ccgi::models {

namespace {

constexpr std::string_view kMagic = "ccgi-model";
constexpr std::int64_t kVersion = 1;

}  // namespace

std::unique_ptr<Model> make_model(std::string_view kind, grammar::Grammar& grammar) {
  if (kind == "HDPArgumentModel") {
    return std::make_unique<HDPArgumentModel>(grammar);
  }
  if (kind == "ArgumentModel") {
    return std::make_unique<ArgumentModel>(grammar);
  }
  if (kind == "PCFGModel") {
    return std::make_unique<PCFGModel>(grammar);
  }
  if (kind == "AAAI12Model") {
    return std::make_unique<AAAI12Model>(grammar);
  }
  throw ModelError("Not a model: " + std::string(kind));
}

void save_model(const std::filesystem::path& file, const Model& model, int save_iterations) {
  const grammar::Grammar& grammar = model.grammar();
  io::ArchiveWriter out(file);
  out.text(kMagic);
  out.integer(kVersion);
  out.text(model.kind());
  out.integer(save_iterations);

  out.text(grammar.tagset().serialize());
  const auto words = grammar.words().entries();
  out.size(words.size());
  for (const auto& [id, word] : words) {
    out.text(word);
  }
  const ccg::Atoms& atoms = grammar.atoms();
  out.size(atoms.size());
  for (std::size_t i = 0; i < atoms.size(); ++i) {
    out.text(atoms.name(ccg::Atom(static_cast<int>(i))));
  }
  const std::vector<ccg::Atom> punctuation = atoms.punctuation();
  out.size(punctuation.size());
  for (const ccg::Atom atom : punctuation) {
    out.text(atoms.name(atom));
  }
  grammar.save(out);

  const std::vector<learning::Distribution*>& distributions = model.distributions();
  out.size(distributions.size());
  for (const learning::Distribution* distribution : distributions) {
    out.text(distribution->identifier);
    distribution->save(out);
    const auto* smoothed = dynamic_cast<const learning::PYDistribution*>(distribution);
    out.text(smoothed != nullptr && smoothed->base != nullptr ? smoothed->base->identifier : std::string());
  }
  model.save_state(out);
  out.close();
}

LoadedModel load_model(const std::filesystem::path& file, grammar::Grammar& grammar) {
  io::ArchiveReader in(file);
  if (in.text() != kMagic) {
    throw io::ArchiveError(file.string() + " is not a model saved by this program");
  }
  const std::int64_t version = in.integer();
  if (version != kVersion) {
    throw io::ArchiveError(file.string() + " has model format " + std::to_string(version) + ", this program reads " +
                           std::to_string(kVersion));
  }
  const std::string kind = in.text();
  LoadedModel loaded;
  loaded.save_iterations = static_cast<int>(in.integer());

  grammar.tagset().deserialize(in.text());
  for (std::size_t n = in.size(); n > 0; --n) {
    static_cast<void>(grammar.words().lex(in.text()));
  }
  ccg::Atoms& atoms = grammar.atoms();
  for (std::size_t n = in.size(); n > 0; --n) {
    static_cast<void>(atoms.intern(in.text()));
  }
  for (std::size_t n = in.size(); n > 0; --n) {
    atoms.add_punctuation(atoms.intern(in.text()));
  }
  grammar.load(in);

  loaded.model = make_model(kind, grammar);
  const std::vector<learning::Distribution*>& distributions = loaded.model->distributions();
  const auto find = [&](const std::string& identifier) -> learning::Distribution* {
    for (learning::Distribution* distribution : distributions) {
      if (distribution->identifier == identifier) {
        return distribution;
      }
    }
    throw io::ArchiveError(file.string() + ": a " + kind + " has no distribution " + identifier);
  };
  if (in.size() != distributions.size()) {
    throw io::ArchiveError(file.string() + ": not the distributions of a " + kind);
  }
  for (std::size_t n = distributions.size(); n > 0; --n) {
    learning::Distribution* distribution = find(in.text());
    distribution->load(in);
    const std::string base = in.text();
    if (!base.empty()) {
      auto* smoothed = dynamic_cast<learning::PYDistribution*>(distribution);
      auto* target = dynamic_cast<learning::PYDistribution*>(find(base));
      if (smoothed == nullptr || target == nullptr) {
        throw io::ArchiveError(file.string() + ": " + distribution->identifier + " cannot have a base");
      }
      smoothed->base = target;
    }
  }
  loaded.model->load_state(in);
  return loaded;
}

}  // namespace ccgi::models
