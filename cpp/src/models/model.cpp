#include "ccgi/models/model.hpp"

#include <cmath>
#include <map>
#include <set>
#include <string>

#include "ccgi/cuda/inside_outside.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/math/log.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::models {

namespace lg = math::log;
using math::MathError;
using parser::BackPointer;
using parser::Chart;
using parser::ChartItem;

namespace {

double alpha_of(const ChartItem& item) {
  if (item.alpha > lg::kOne || item.alpha == lg::kZero) {
    throw MathError("We have a problem: alpha = " + std::to_string(item.alpha));
  }
  return item.alpha;
}

double beta_of(const ChartItem& item) {
  if (item.beta > lg::kOne || item.beta == lg::kZero) {
    throw MathError("We have a problem: beta = " + std::to_string(item.beta));
  }
  return item.beta;
}

void update_alpha(ChartItem& item, double value) {
  if (value == lg::kZero) {
    throw MathError("Adding ZERO to inside probability?");
  }
  item.alpha = lg::add(item.alpha, value);
}

void update_beta(ChartItem& item, double value) {
  if (value == lg::kZero || value > lg::kOne) {
    throw MathError("Bad Beta: " + std::to_string(value));
  }
  item.beta = lg::add(item.beta, value);
}

// Forgets the scores of the last pass. Only what that pass reached has any.
void reset(ChartItem& item) {
  if (!item.computed_probability) {
    return;
  }
  item.computed_probability = false;
  item.computed_counts = false;
  item.alpha = lg::kZero;
  item.beta = lg::kZero;
  item.seen_parents = 0;
  for (BackPointer& bp : item.children) {
    reset(*bp.left);
    if (bp.right != nullptr) {
      reset(*bp.right);
    }
  }
}

}  // namespace

void Model::update() {
  for (learning::Distribution* distribution : distributions_) {
    distribution->update();
  }
}

void Model::init() {
  for (learning::Distribution* distribution : distributions_) {
    distribution->init();
  }
  initialized = true;
}

learning::Pair Model::backoff(const learning::Pair& /*context*/, const learning::Distribution& distribution) const {
  throw ModelError("Invalid distribution: " + distribution.identifier);
}

std::string Model::pretty_cond(const learning::Pair& context, const learning::Distribution& /*distribution*/) const {
  std::string text = "P:";
  for (int i = 0; i < context.size; ++i) {
    text += i > 0 ? " " : "";
    text += grammar().pretty(context.variable(i));
  }
  return text;
}

std::string Model::pretty_outcome(std::int64_t outcome, const learning::Distribution& /*distribution*/) const {
  return grammar().pretty(outcome);
}

void Model::print(std::string_view prefix) {
  if (!configuration().print_models_verbose) {
    return;
  }
  for (learning::Distribution* distribution : distributions_) {
    distribution->print(configuration().folder, prefix);
  }
}

void Model::save_state(io::ArchiveWriter& out) const { out.boolean(initialized); }

void Model::load_state(io::ArchiveReader& in) { initialized = in.boolean(); }

void Model::print_lexicon() const {
  if (!configuration().print_models_verbose) {
    return;
  }
  std::map<std::string, std::set<std::string>> tags_of;
  for (const auto& [children, rules] : grammar().all_rules()) {
    for (const grammar::Rule& rule : rules) {
      if (!rule.is_binary() && rule.type == grammar::RuleType::PRODUCTION &&
          grammar().unary_check(rule.a, rule.b) != grammar::Valid::Invalid) {
        tags_of[grammar().pretty(rule.a)].insert(grammar().pretty(rule.b));
      }
    }
  }
  io::TextWriter output(std::filesystem::path(configuration().folder) / "Lexicon.gz");
  std::string line;
  for (const auto& [category, tags] : tags_of) {
    line.clear();
    util::pad_right(line, category, 20);
    line += "    ";
    for (const std::string& tag : tags) {
      line += tag + " ";
    }
    line += '\n';
    output.write(line);
  }
  output.close();
}

double Model::inside(Chart& chart) const {
  chart.likelihood = lg::kZero;
  if (chart.success()) {
    reset(*chart.top);
    inside_recurse(chart, *chart.top);
    chart.likelihood = alpha_of(*chart.top);
    chart.top->beta = lg::kOne;
  }
  if (chart.likelihood > lg::kOne || chart.likelihood == lg::kZero) {
    throw MathError("Inside P (" + std::to_string(chart.likelihood) + ") invalid for parseable sentence");
  }
  return chart.likelihood;
}

void Model::inside_recurse(const Chart& chart, ChartItem& parent) const {
  if (parent.computed_probability) {
    return;
  }
  parent.computed_probability = true;
  if (parent.children.empty()) {  // the words are observed
    parent.alpha = lg::kOne;
    return;
  }
  for (BackPointer& bp : parent.children) {
    const double p = prob(chart, parent, bp);
    inside_recurse(chart, *bp.left);
    if (bp.is_unary()) {
      update_alpha(parent, lg::mul(alpha_of(*bp.left), p));
    } else {
      inside_recurse(chart, *bp.right);
      update_alpha(parent, lg::mul(alpha_of(*bp.left), alpha_of(*bp.right), p));
    }
  }
}

void Model::outside(Chart& chart) const { outside_recurse(chart, *chart.top); }

// An item is expanded once all its parents have added to its outside score.
void Model::outside_recurse(const Chart& chart, ChartItem& parent) const {
  parent.seen_parents = 0;
  for (BackPointer& bp : parent.children) {
    const double p = prob(chart, parent, bp);
    ChartItem& head = *bp.left;
    if (bp.is_unary()) {
      update_beta(head, lg::mul(beta_of(parent), p));
      head.seen_parents += 1;
      if (head.seen_parents == head.parents && !head.children.empty()) {
        outside_recurse(chart, head);
      }
    } else {
      ChartItem& sister = *bp.right;
      head.seen_parents += 1;
      sister.seen_parents += 1;
      update_beta(head, lg::mul(beta_of(parent), alpha_of(sister), p));
      update_beta(sister, lg::mul(beta_of(parent), alpha_of(head), p));
      if (head.seen_parents == head.parents && !head.children.empty()) {
        outside_recurse(chart, head);
      }
      if (sister.seen_parents == sister.parents && !sister.children.empty()) {
        outside_recurse(chart, sister);
      }
    }
  }
}

void Model::counts(Chart& chart, learning::CountsArray& counts) { counts_recurse(chart, *chart.top, counts); }

void Model::counts_recurse(const Chart& chart, ChartItem& parent, learning::CountsArray& counts) {
  if (parent.computed_counts) {
    return;
  }
  parent.computed_counts = true;
  for (BackPointer& bp : parent.children) {
    ChartItem& head = *bp.left;
    if (bp.is_unary()) {
      const double update =
          lg::div(lg::mul(beta_of(parent), alpha_of(head), prob(chart, parent, bp)), chart.likelihood);
      count(chart, parent, bp, update, counts);
      if (!head.children.empty()) {
        counts_recurse(chart, head, counts);
      }
    } else {
      ChartItem& sister = *bp.right;
      const double update = lg::div(
          lg::mul(beta_of(parent), alpha_of(head), alpha_of(sister), prob(chart, parent, bp)), chart.likelihood);
      count(chart, parent, bp, update, counts);
      if (!head.children.empty()) {
        counts_recurse(chart, head, counts);
      }
      if (!sister.children.empty()) {
        counts_recurse(chart, sister, counts);
      }
    }
  }
}

namespace {

struct BlockResult {
  learning::CountsArray counts;
  std::vector<double> ll;
};

constexpr std::size_t kBlock = 16;  // sentences whose counts are summed together

}  // namespace

learning::CountsArray expected_counts(const parser::Charts& charts, Model& model, util::ThreadPool& pool) {
  learning::CountsArray accumulated;
  for (learning::Distribution* distribution : model.distributions()) {
    accumulated.add_dist(*distribution);
  }
  model.ll.clear();
  util::ordered_blocks(
      pool, charts.size(), kBlock,
      [&](std::size_t begin, std::size_t end, int /*worker*/) {
        BlockResult result;
        for (std::size_t i = begin; i < end; ++i) {
          parser::Chart& chart = *charts[i];
          if (chart.success()) {
            model.inside(chart);
            model.outside(chart);
            model.counts(chart, result.counts);
            result.ll.push_back(chart.likelihood);
          }
        }
        return result;
      },
      [&](BlockResult&& result) {
        accumulated.add_all(result.counts);
        model.ll.insert(model.ll.end(), result.ll.begin(), result.ll.end());
      });
  return accumulated;
}

void inside_outside(const parser::Charts& charts, Model& model, double threshold, const LikelihoodListener& listener,
                    util::ThreadPool* pool, std::vector<std::string>* notes, cuda::Session* session) {
  cuda::Stats stats;
  const auto batched = [&](cuda::Backend& backend) {
    cuda::inside_outside(charts, model, threshold, listener, *pool, backend, &stats, session);
    if (notes != nullptr) {
      notes->push_back(backend.description());
      notes->push_back(stats.forest_summary());
      notes->push_back(stats.timing_summary());
    }
  };
  util::ThreadPool alone(1);
  if (pool == nullptr) {
    pool = &alone;
    session = nullptr;  // batches kept would refer to this pool
  }
  const config::Configuration& c = model.configuration();
  config::IOBackend where = c.io_backend;
  if (where == config::IOBackend::cpu &&
      (dynamic_cast<ArgumentModel*>(&model) == nullptr || c.train_k != 1 || c.viterbi)) {
    where = config::IOBackend::recursive;  // the batches only know the argument models
  }
  if (where == config::IOBackend::cpu) {
    batched(*cuda::threaded_backend(*pool));
    return;
  }
  if (where != config::IOBackend::recursive) {
    batched(where == config::IOBackend::cuda ? cuda::cuda_backend() : cuda::reference_backend());
    return;
  }
  double previous = lg::kZero;
  for (int iteration = 0; iteration <= model.configuration().max_iterations; ++iteration) {
    expected_counts(charts, model, *pool).update_distributions();

    const double likelihood = lg::sorted_product(model.ll);
    if (listener) {
      listener(likelihood);
    }
    const double change = std::abs((previous - likelihood) / previous);
    if (change < threshold || lg::equal(previous, likelihood)) {
      break;
    }
    if (likelihood == lg::kZero) {  // none of the sentences has a parse
      break;
    }
    previous = likelihood;
    model.update();
  }
}

}  // namespace ccgi::models
