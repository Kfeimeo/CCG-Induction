#include "ccgi/models/hdp_argument_model.hpp"

#include <cmath>
#include <filesystem>
#include <format>
#include <memory>

#include "ccgi/io/text_file.hpp"
#include "ccgi/math/log.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::models {

using grammar::RuleType;
using learning::CountsArray;
using learning::Pair;
using parser::BackPointer;
using parser::Chart;
using parser::ChartItem;
namespace lg = math::log;

namespace {

std::int64_t tag_at(const Chart& chart, int position) { return chart.tags().at(static_cast<std::size_t>(position)); }
std::int64_t word_at(const Chart& chart, int position) { return chart.words().at(static_cast<std::size_t>(position)); }

double hyper(const config::Configuration& c, std::size_t index) {
  if (c.alpha_power.size() < 4) {
    throw ModelError("The HDP argument model needs four values of alphaPower");
  }
  return c.alpha_power[index];
}

}  // namespace

HDPArgumentModel::HDPArgumentModel(grammar::Grammar& g)
    : ArgumentModel(g),
      base_args(*this, "base_Args", g.configuration(), hyper(g.configuration(), 0), g.configuration().log_discount(), true),
      base_tags(*this, "base_Tags", g.configuration(), hyper(g.configuration(), 1), g.configuration().log_discount(), true),
      base_words(*this, "base_Words", g.configuration(), hyper(g.configuration(), 2), g.configuration().log_discount(),
                 false),
      base_punct(*this, "base_Punct", g.configuration(), hyper(g.configuration(), 3), g.configuration().log_discount(),
                 true),
      p_punct_prev(*this, "p_PunctPrev", g.configuration(), hyper(g.configuration(), 3),
                   g.configuration().log_discount(), true),
      base_has_punct(*this, "base_HasPunct", g.configuration(), hyper(g.configuration(), 3),
                     g.configuration().log_discount(), true),
      p_has_punct_no_hist(*this, "p_HasPunctNoHist", g.configuration(), hyper(g.configuration(), 3),
                          g.configuration().log_discount(), true) {
  const config::Configuration& c = g.configuration();
  const double discount = c.log_discount();
  base_args.dirichlet_prior = true;
  p_arg.process_parameters(hyper(c, 0), discount, true);
  base_tags.dirichlet_prior = true;
  p_tag.process_parameters(hyper(c, 1), discount, true);
  beta_ = g.lex("#BETA#");
  beta_array_ = Pair{beta_};
  base_words.dirichlet_prior = true;
  p_word.process_parameters(hyper(c, 2), discount, false);
  p_punct.process_parameters(hyper(c, 3), discount, true);
  p_has_punct.process_parameters(hyper(c, 3), discount, true);
  for (learning::Distribution* distribution : {&base_args, &base_tags, &base_words, &base_punct, &p_punct_prev,
                                               &base_has_punct, &p_has_punct_no_hist}) {
    distributions_.push_back(distribution);
  }
}

void HDPArgumentModel::init() {
  p_comb.init();
  p_type.init();
  base_args.init_sticks();
  base_tags.init_sticks();
  base_words.init_sticks();
  p_word.init_from(base_words);
  p_tag.init_from(base_tags);
  p_arg.init_from(base_args);
  if (!configuration().ignore_punctuation) {
    base_punct.init_sticks();
    p_punct_prev.init_from(base_punct);
    p_punct.init_from(p_punct_prev);
    base_has_punct.init_sticks();
    p_has_punct_no_hist.init_from(base_has_punct);
    p_has_punct.init_from(p_has_punct_no_hist);
  }
  initialized = true;
}

void HDPArgumentModel::new_sticks() {
  base_args.new_sticks();
  base_tags.new_sticks();
  base_words.new_sticks();
  p_word.new_sticks();
  p_tag.new_sticks();
  p_arg.new_sticks();
  if (!configuration().ignore_punctuation) {
    base_punct.new_sticks();
    p_punct_prev.new_sticks();
    p_punct.new_sticks();
    base_has_punct.new_sticks();
    p_has_punct_no_hist.new_sticks();
    p_has_punct.new_sticks();
  }
}

void HDPArgumentModel::disallow_low_cond_prob_cats() {
  initialized = false;
  grammar::Grammar& g = grammar();
  // p(c | t) = p(t | c) p(c) / p(t), with p(c) the share of the tag counts
  // that are the category's.
  double total = lg::kZero;
  for (const auto& [pair, count] : base_tags.counts) {
    total = lg::add(total, count);
  }
  std::map<std::int64_t, std::map<std::int64_t, double>> conditional;  // tag, category
  for (const auto& [pair, p_t] : base_tags.probabilities) {
    const std::int64_t tag = pair.outcome;
    std::map<std::int64_t, double>& of_tag = conditional[tag];
    of_tag.clear();
    for (const auto& [category, outcomes] : p_tag.contexts) {
      const Pair tag_of_category(tag, category);
      if (!p_tag.probabilities.contains(tag_of_category)) {
        continue;
      }
      double count_c = lg::kZero;
      for (const Pair& other : outcomes) {
        count_c = lg::add(count_c, p_tag.counts.at(other));
      }
      of_tag[category.variable(0)] = lg::div(lg::mul(p_tag.p(tag_of_category), lg::div(count_c, total)), p_t);
    }
  }

  std::unique_ptr<io::TextWriter> lexicon;
  if (configuration().print_models_verbose) {
    lexicon = std::make_unique<io::TextWriter>(std::filesystem::path(configuration().folder) /
                                               std::format("Lexicon{}.txt.gz", lexicon_count_));
  }
  const data::Tagset& tagset = g.tagset();
  for (const data::Pos tag : tagset.tags()) {
    // A copy: the grammar may not have the tag yet.
    const grammar::RuleSet rules = g.rules(g.lex(tagset.name(tag)));
    for (const grammar::Rule& rule : rules) {
      const auto of_tag = conditional.find(rule.b);
      const double* known = nullptr;
      if (of_tag != conditional.end()) {
        const auto found = of_tag->second.find(rule.a);
        if (found != of_tag->second.end()) {
          known = &found->second;
        }
      }
      if (!tagset.is_punctuation(tag) && !tagset.is_conjunction(tag) &&
          (known == nullptr || std::exp(*known) < configuration().cond_prob_threshold)) {
        g.set_unary_check(rule.a, rule.b, grammar::Valid::Invalid);
      }
      if (lexicon) {
        // "%13.10f   %-15s  %-5s\n"
        std::string line;
        util::pad_left(line, util::java_fixed(known != nullptr ? std::exp(*known) : -1.0, 10), 13);
        line += "   ";
        util::pad_right(line, g.pretty(rule.a), 15);
        line += "  ";
        util::pad_right(line, g.pretty(rule.b), 5);
        line += '\n';
        lexicon->write(line);
      }
    }
  }
  if (lexicon) {
    lexicon->close();
  }
  lexicon_count_ += 1;
}

void HDPArgumentModel::remap_emissions(Chart& chart, const std::vector<std::int64_t>& new_tags,
                                       const std::vector<std::int64_t>& new_words,
                                       const std::vector<data::Pos>& clusters) {
  if (!chart.success()) {
    return;
  }
  inside(chart);
  outside(chart);
  remap_recurse(chart, *chart.top, new_tags, new_words, clusters);
}

void HDPArgumentModel::remap_recurse(Chart& chart, ChartItem& parent, const std::vector<std::int64_t>& new_tags,
                                     const std::vector<std::int64_t>& new_words,
                                     const std::vector<data::Pos>& clusters) {
  if (parent.computed_counts) {
    return;
  }
  parent.computed_counts = true;
  for (BackPointer& bp : parent.children) {
    if (bp.rule.type != RuleType::PRODUCTION) {
      remap_recurse(chart, *bp.left, new_tags, new_words, clusters);
      if (!bp.is_unary()) {
        remap_recurse(chart, *bp.right, new_tags, new_words, clusters);
      }
      continue;
    }
    const double update = lg::div(lg::mul(parent.beta, bp.left->alpha, prob(chart, parent, bp)), chart.likelihood);
    const auto x = static_cast<std::size_t>(parent.x);
    const std::int64_t old_tag = chart.tags().at(x);
    const std::int64_t old_word = chart.words().at(x);
    if (!punctuation_token(chart, parent.x)) {
      chart.set_token(parent.x, new_tags.at(x), new_words.at(x));
      grammar().new_lex_cats()[clusters.at(x)].insert(grammar().category(parent.category));
    }
    add_emit(chart, parent, bp, update);
    chart.set_token(parent.x, old_tag, old_word);
  }
}

Pair HDPArgumentModel::backoff(const Pair& context, const learning::Distribution& distribution) const {
  if (&distribution == &p_word || &distribution == &p_arg || &distribution == &p_tag ||
      &distribution == &p_has_punct_no_hist) {
    return beta_array_;
  }
  if (&distribution == &p_punct) {
    return {context.variable(0), context.variable(1)};
  }
  if (&distribution == &p_punct_prev || &distribution == &p_has_punct) {
    return {context.variable(0)};
  }
  throw ModelError("Invalid distribution: " + distribution.identifier);
}

void HDPArgumentModel::update() {
  if (lexical_transition) {  // only the words
    base_words.update_mle();
    p_word.update_variational();
    lexical_transition = false;
    return;
  }
  p_comb.update_mle();
  p_type.update_mle();
  base_args.update_mle();
  p_arg.update_variational();
  base_tags.update_mle();
  p_tag.update_variational();
  base_words.update_mle();
  p_word.update_variational();
  if (!configuration().ignore_punctuation) {
    base_punct.update_mle();
    p_punct_prev.update_variational();
    p_punct.update_variational();
    base_has_punct.update_mle();
    p_has_punct_no_hist.update_variational();
    p_has_punct.update_variational();
  }
}

std::string HDPArgumentModel::pretty_cond(const Pair& context, const learning::Distribution& d) const {
  if (&d == &base_args || &d == &base_tags || &d == &base_words || &d == &p_has_punct_no_hist ||
      &d == &base_punct || &d == &base_has_punct) {
    return "Beta:" + word(context.variable(0));
  }
  if (&d == &p_punct_prev) {
    return "D:" + word(context.variable(0)) + " T:" + word(context.variable(1));
  }
  return ArgumentModel::pretty_cond(context, d);
}

std::string HDPArgumentModel::pretty_outcome(std::int64_t outcome, const learning::Distribution& d) const {
  if (&d == &base_args) {
    return "Y:" + grammar().pretty(outcome);
  }
  if (&d == &base_tags) {
    return "t:" + grammar().pretty(outcome);
  }
  if (&d == &base_words) {
    return "w:" + grammar().pretty(outcome);
  }
  if (&d == &base_punct || &d == &p_punct_prev) {
    return "m:" + grammar().pretty(outcome);
  }
  if (&d == &base_has_punct || &d == &p_has_punct_no_hist) {
    return "D:" + word(outcome);
  }
  return ArgumentModel::pretty_outcome(outcome, d);
}

// ---------------------------------------------------------------- counts

void HDPArgumentModel::count(const Chart& chart, const ChartItem& parent, const BackPointer& bp, double value,
                             CountsArray& counts) {
  const bool punctuated = !configuration().ignore_punctuation;
  if (punctuated && punctuation_rule(bp)) {
    punctuation_count(counts, value, chart, parent, bp);
    return;
  }
  const std::int64_t tag = tag_at(chart, parent.x);
  const std::int64_t word = word_at(chart, parent.x);
  if (lexical_transition && bp.type == lex) {
    counts.add(p_word, emit_word_cond(parent), word, value);
    counts.add(base_words, beta_array_, word, value);
  } else {
    counts.add(p_type, type_cond(parent), bp.type, value);
    if (bp.type == lex) {
      counts.add(p_tag, emit_cond(parent), tag, value);
      counts.add(base_tags, beta_array_, tag, value);
      counts.add(p_word, emit_word_cond(parent), word, value);
      counts.add(base_words, beta_array_, word, value);
    } else {
      counts.add(p_arg, arg_cond(parent, bp), bp.y, value);
      counts.add(p_comb, comb_cond(parent, bp), bp.combinator, value);
      counts.add(base_args, beta_array_, bp.y, value);
    }
  }
  if (punctuated) {
    punctuation_count(counts, value, chart, parent, bp);
  }
}

void HDPArgumentModel::punctuation_count(CountsArray& counts, double value, const Chart& chart,
                                         const ChartItem& parent, const BackPointer& bp) {
  if (bp.rule.type == RuleType::FW_PUNCT) {
    const std::int64_t tag = tag_at(chart, bp.left->x);
    counts.add(p_has_punct_no_hist, left_array_, true_id, value);
    counts.add(base_has_punct, beta_array_, true_id, value);
    counts.add(p_punct_prev, punct_prev(left, bp.right->punc), tag, value);
    counts.add(base_punct, left_array_, tag, value);
  } else if (bp.rule.type == RuleType::BW_PUNCT) {
    const std::int64_t tag = tag_at(chart, bp.right->x);
    counts.add(p_has_punct_no_hist, right_array_, true_id, value);
    // As in the reference: counted under the side, a context the base
    // distribution does not have, so these counts are never used.
    counts.add(base_has_punct, right_array_, true_id, value);
    counts.add(p_punct_prev, punct_prev(right, bp.left->punc), tag, value);
    counts.add(base_punct, right_array_, tag, value);
  } else if (!bp.is_unary() || bp.rule.type == RuleType::TYPE_TOP) {
    counts.add(p_has_punct_no_hist, left_array_, false_id, value);
    counts.add(p_has_punct_no_hist, right_array_, false_id, value);
    counts.add(base_has_punct, beta_array_, false_id, value);
    counts.add(base_has_punct, beta_array_, false_id, value);
  }
  ArgumentModel::punctuation_count(counts, value, chart, parent, bp);
}

// ---------------------------------------------------------------- contexts

void HDPArgumentModel::add_emit(Chart& chart, ChartItem& parent, BackPointer& bp, double v) {
  if (!configuration().ignore_punctuation && punctuation_token(chart, bp.left->x)) {
    return;
  }
  if (!test_) {
    const std::int64_t tag = tag_at(chart, parent.x);
    const std::int64_t word = word_at(chart, parent.x);
    base_tags.add_context(beta_array_, tag);
    base_words.add_context(beta_array_, word);
    prior_counts.add(base_tags, beta_array_, tag, v);
    prior_counts.add(base_words, beta_array_, word, v);
  }
  ArgumentModel::add_emit(chart, parent, bp, v);
}

void HDPArgumentModel::add_y(Chart& chart, ChartItem& parent, BackPointer& bp, double v) {
  if (!test_ && !punctuation_rule(bp)) {
    base_args.add_context(beta_array_, bp.y);
    prior_counts.add(base_args, beta_array_, bp.y, v);
  }
  ArgumentModel::add_y(chart, parent, bp, v);
}

void HDPArgumentModel::add_punct_y(Chart& chart, ChartItem& parent, BackPointer& bp, double v) {
  if (test_) {
    return;
  }
  if (punctuation_rule(bp)) {
    const bool forward = bp.rule.type == RuleType::FW_PUNCT;
    const Pair& side = forward ? left_array_ : right_array_;
    const std::int64_t tag = tag_at(chart, (forward ? bp.left : bp.right)->x);
    const Pair previous = forward ? punct_prev(left, bp.right->punc) : punct_prev(right, bp.left->punc);
    base_has_punct.add_context(beta_array_, true_id);
    p_has_punct_no_hist.add_context(side, true_id);
    base_punct.add_context(side, tag);
    p_punct_prev.add_context(previous, tag);
    prior_counts.add(base_punct, side, tag, v);
    if (prior()) {
      prior_counts.add(base_has_punct, beta_array_, true_id, v);
      prior_counts.add(p_has_punct_no_hist, side, true_id, v);
      prior_counts.add(p_punct_prev, previous, tag, v);
    }
  } else if (!configuration().ignore_punctuation && !bp.is_unary()) {
    base_has_punct.add_context(beta_array_, false_id);
    p_has_punct_no_hist.add_context(left_array_, false_id);
    p_has_punct_no_hist.add_context(right_array_, false_id);
    if (prior()) {
      prior_counts.add(base_has_punct, beta_array_, false_id, v);
      prior_counts.add(base_has_punct, beta_array_, false_id, v);
      prior_counts.add(p_has_punct_no_hist, left_array_, false_id, v);
      prior_counts.add(p_has_punct_no_hist, right_array_, false_id, v);
    }
  }
  ArgumentModel::add_punct_y(chart, parent, bp, v);
}

void HDPArgumentModel::add_top(Chart& chart, ChartItem& parent, ChartItem& child, double v) {
  if (test_ || configuration().ignore_punctuation) {
    return;
  }
  base_has_punct.add_context(beta_array_, false_id);
  p_has_punct_no_hist.add_context(left_array_, false_id);
  p_has_punct_no_hist.add_context(right_array_, false_id);
  if (prior()) {
    prior_counts.add(base_has_punct, beta_array_, false_id, v);
    prior_counts.add(base_has_punct, beta_array_, false_id, v);
    prior_counts.add(p_has_punct_no_hist, left_array_, false_id, v);
    prior_counts.add(p_has_punct_no_hist, right_array_, false_id, v);
  }
  ArgumentModel::add_top(chart, parent, child, v);
}

}  // namespace ccgi::models
