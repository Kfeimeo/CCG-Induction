#include "ccgi/parser/induction_parser.hpp"

#include <optional>
#include <string>
#include <utility>

#include "ccgi/ccg/category.hpp"
#include "ccgi/grammar/combinator.hpp"
#include "ccgi/grammar/normal_form.hpp"

namespace ccgi::parser {

using config::Action;
using grammar::Rule;
using grammar::RuleDirection;
using grammar::RuleType;
using grammar::Valid;

InductionParser::InductionParser(grammar::Grammar& grammar, Action action)
    : grammar_(&grammar), action_(action), test_(action == Action::Test || action == Action::SupervisedTest) {}

void InductionParser::parse(Chart& chart) {
  const int n = chart.length();
  for (int s = 0; s < n; ++s) {
    for (int i = 0; i < n - s; ++i) {
      if (s == 0) {
        lexical_cell(chart, i);
      } else {
        binary_cell(chart, i, i + s);
      }
    }
  }
  check_for_success(chart);
}

void InductionParser::lexical_cell(Chart& chart, int i) {
  const config::Configuration& c = grammar_->configuration();
  Cell& cell = chart.new_cell(i, i);
  lexical_items(chart, cell, i);
  unary(chart, cell, RuleType::TYPE_CHANGE);
  if (c.type_raising || action_ == Action::SupervisedTest) {
    unary(chart, cell, RuleType::FW_TYPERAISE);
    unary(chart, cell, RuleType::BW_TYPERAISE);
  }
}

// The lexical categories of a token: those it is annotated with, or else
// everything the grammar has for its tag (InductionChart.getLex).
void InductionParser::lexical_items(Chart& chart, Cell& cell, int i) {
  const config::Configuration& c = grammar_->configuration();
  const data::Tagset& tagset = grammar_->tagset();
  const data::Sentence& sentence = chart.sentence();
  const data::LexicalToken& token = sentence.get(i);
  const data::Pos tag = sentence.tag(i);
  const std::int64_t lex = grammar_->lex(tagset.name(tag));

  grammar::RuleSet rules;
  if (token.categories() && !token.categories()->empty()) {
    for (const std::int64_t category : *token.categories()) {
      if (const std::optional<Rule> rule = grammar_->get_rule(category, lex, RuleType::PRODUCTION, true)) {
        rules.insert(*rule);
      }
    }
  } else {
    rules = grammar_->rules(lex);
  }
  for (const Rule& rule : rules) {
    const ccg::Category* category = grammar_->find_category(rule.a);
    if (c.hard_entity_n_constraints && chart.full_entity(i, i) && !ccg::is_n(category)) {
      continue;
    }
    // A conjunction is only something else at the edges of the sentence.
    if (rule.a == grammar_->p_nt ||
        (tagset.is_conjunction(tag) && !tagset.is_punctuation(tag) && !ccg::is_conj(category) &&
         cell.x != sentence.first_word && cell.x != sentence.last_word)) {
      continue;
    }
    const Valid known = grammar_->unary_check(rule.a, rule.b);
    if (known == Valid::Valid || (!test_ && (known == Valid::Unused || known == Valid::Unknown))) {
      cell.add(chart.lexical_item(cell, rule));
    }
  }
}

void InductionParser::binary_cell(Chart& chart, int i, int j) {
  const config::Configuration& c = grammar_->configuration();
  Cell& cell = chart.new_cell(i, j);
  if (!chart.punctuation_bracketing(i, j) || (c.hard_bracket_constraints && chart.crossing_brackets(i, j))) {
    return;
  }
  for (int k = i; k < j; ++k) {
    const Cell& left = *chart.cell(i, k);
    const Cell& right = *chart.cell(k + 1, j);
    for (const auto& [left_category, left_items] : left.cats()) {
      for (const auto& [right_category, right_items] : right.cats()) {
        if (grammar::can_combine(*grammar_, left_category, right_category, action_)) {
          combine(chart, cell, left_items, right_items, grammar_->rules(left_category, right_category));
        }
      }
    }
  }
  unary(chart, cell, RuleType::TYPE_CHANGE);
  if ((!c.lex_tr_only && c.type_raising) || action_ == Action::SupervisedTest) {
    unary(chart, cell, RuleType::FW_TYPERAISE);
    unary(chart, cell, RuleType::BW_TYPERAISE);
  }
}

bool max_projection_punctuation(const Rule& rule, const ChartItem& left, const ChartItem& right) noexcept {
  if (rule.type == RuleType::FW_PUNCT) {
    return right.punc != Punctuation::BW;
  }
  if (rule.type == RuleType::BW_PUNCT) {
    return true;
  }
  if (left.punc == Punctuation::None && right.punc == Punctuation::None) {
    return true;
  }
  const bool left_raised = grammar::is_type_raising(left.type);
  const bool right_raised = grammar::is_type_raising(right.type);
  // The child with punctuation must be the argument, not the functor.
  if (left.punc != Punctuation::None && ((rule.head == RuleDirection::Right && !right_raised) ||
                                         (rule.head == RuleDirection::Left && left_raised))) {
    return true;
  }
  if (right.punc != Punctuation::None && ((rule.head == RuleDirection::Left && !left_raised) ||
                                          (rule.head == RuleDirection::Right && right_raised))) {
    return true;
  }
  return false;
}

void InductionParser::combine(Chart& chart, Cell& cell, const Cell::Items& left, const Cell::Items& right,
                              const grammar::RuleSet& rules) {
  const config::Configuration& c = grammar_->configuration();
  for (const Rule& rule : rules) {
    if (c.hard_entity_n_constraints && chart.full_entity(cell.x, cell.y) &&
        !ccg::is_n(grammar_->find_category(rule.a))) {
      continue;
    }
    if (test_ && !grammar_->required_rules.contains(rule)) {
      continue;
    }
    for (ChartItem* b : left) {
      const bool b_modifier = grammar_->category(b->category).modifier;
      for (ChartItem* d : right) {
        if (grammar::within_parsing_power(action_, b->type, b_modifier, d->type,
                                          grammar_->category(d->category).modifier, rule.type) &&
            grammar::binary_normal_form(c.normal_form, rule.type, rule.arity, b->type, b->arity, d->type,
                                        d->arity) &&
            (action_ == Action::SupervisedTest || max_projection_punctuation(rule, *b, *d))) {
          chart.add_binary(cell, rule, *b, *d);
        }
      }
    }
  }
}

void InductionParser::unary(Chart& chart, Cell& cell, RuleType type) {
  const config::Configuration& c = grammar_->configuration();
  // New items join the cell at the end: a rule does not apply to its own output.
  std::vector<ChartItem*> fresh;
  for (ChartItem* item : cell.values()) {
    for (const Rule& rule : grammar_->rules(item->category)) {
      if (rule.type != type) {
        continue;
      }
      const Valid known = grammar_->unary_check(rule.a, rule.b);
      if (known == Valid::Invalid || (known == Valid::Unused && test_)) {
        continue;
      }
      if (known == Valid::Unknown) {
        throw grammar::ParseFailure("Invalid outcome: Unknown for " + grammar_->rule_to_string(rule));
      }
      if (!grammar::unary_normal_form(c.normal_form, item->type, rule.type)) {
        continue;
      }
      ChartItem* parent = cell.find(rule.a, rule.type, 0, Punctuation::None);
      if (parent == nullptr) {
        for (ChartItem* candidate : fresh) {
          if (candidate->same_class(rule.a, rule.type, 0, Punctuation::None)) {
            parent = candidate;
            break;
          }
        }
      }
      if (parent == nullptr) {
        parent = chart.new_item(cell, rule.a, rule.type, 0);
        fresh.push_back(parent);
      }
      parent->children.push_back(BackPointer{rule, item, nullptr});
      parent->parses += item->parses;
    }
  }
  for (ChartItem* item : fresh) {
    cell.add(item);
  }
}

namespace {

// S, or S|N when TOP may rewrite to complex categories.
bool sentence_category(const ccg::Category& category, bool complex_top) {
  return ccg::is_s(category) || (complex_top && category.direction() != ccg::Direction::None &&
                                 ccg::is_s(category.result()) && ccg::is_n(category.argument()));
}

}  // namespace

void InductionParser::check_for_success(Chart& chart) {
  chart.parses = 0;
  chart.top = nullptr;
  if (chart.length() == 0) {
    return;
  }
  const config::Configuration& c = grammar_->configuration();
  Cell& cell = *chart.cell(0, chart.length() - 1);
  if ((test_ && chart.sentence().length_no_punct() > c.longest_test_sentence) || cell.empty()) {
    return;
  }
  const std::vector<ChartItem*> items = cell.values();
  bool has_sentence = false;
  for (const ChartItem* item : items) {
    has_sentence = has_sentence || sentence_category(grammar_->category(item->category), c.complex_top);
  }
  const bool statement = chart.sentence().is_statement();
  ChartItem* top = chart.new_item(cell, grammar_->top, RuleType::TYPE_TOP, 0);
  for (ChartItem* item : items) {
    const ccg::Category& category = grammar_->category(item->category);
    // A sentence if there is one, otherwise any fragment TOP may rewrite to.
    const bool valid = has_sentence ? statement && sentence_category(category, c.complex_top)
                                    : c.complex_top || category.direction() == ccg::Direction::None;
    if (!valid) {
      continue;
    }
    const std::optional<Rule> rule = grammar_->get_rule(grammar_->top, item->category, RuleType::TYPE_TOP, false);
    if (rule && (!test_ || grammar_->required_rules.contains(*rule))) {
      top->children.push_back(BackPointer{*rule, item, nullptr});
      top->parses += item->parses;
    }
  }
  if (top->children.empty()) {
    return;
  }
  cell.add(top);
  chart.top = top;
  chart.parses = top->parses;
}

Charts parse_corpus(config::Configuration& configuration, grammar::Grammar& grammar, data::Sentences& corpus,
                    Action action) {
  configuration.complex_args = false;
  grammar.first_prepare = false;
  InductionParser parser(grammar, action);
  ContextBuilder contexts(grammar, parser.test());
  Charts charts;
  corpus.reset_index();
  while (const data::Sentence* sentence = corpus.next()) {
    auto chart = std::make_unique<Chart>(*sentence, grammar);
    parser.parse(*chart);
    chart->clean_forest(parser.test(), contexts);
    if (chart->success()) {
      charts.push_back(std::move(chart));
    }
  }
  corpus.reset_index();
  return charts;
}

}  // namespace ccgi::parser
