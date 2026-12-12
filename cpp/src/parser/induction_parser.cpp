#include <memory_resource>
#include <optional>
#include <string>
#include <utility>

#include "ccgi/ccg/category.hpp"
#include "ccgi/grammar/combinator.hpp"
#include "ccgi/grammar/induction.hpp"
#include "ccgi/grammar/normal_form.hpp"
#include "ccgi/util/thread_pool.hpp"

#ifdef CCGI_ENABLE_MODULES
import ccgi.parser;
#else
#include "ccgi/parser/induction_parser.hpp"
#include "ccgi/parser/tree.hpp"
#endif

namespace ccgi::parser {

using config::Action;
using grammar::Rule;
using grammar::RuleDirection;
using grammar::RuleType;
using grammar::Valid;

InductionParser::InductionParser(grammar::Grammar& grammar, Action action)
    : grammar_(&grammar), action_(action), test_(action == Action::Test || action == Action::SupervisedTest) {}

void InductionParser::parse(Chart& chart) {
  const std::optional<data::JsonSentence>& json = chart.sentence().json;
  if (json && json->syn_pars && !json->syn_pars->empty() && json->syn_pars->front().syn_par) {
    from_auto(chart);
  } else if (action_ == Action::Supervised) {
    from_auto(chart);
    for (int i = 0; i < chart.length(); ++i) {
      for (int j = i; j < chart.length(); ++j) {
        if (const Cell* cell = chart.cell(i, j)) {
          for (ChartItem* item : cell->values()) {
            item->parses = 1;
          }
        }
      }
    }
  } else {
    cyk(chart);
  }
}

namespace {

bool same_item(const ChartItem* one, const ChartItem* two) {
  if (one == nullptr || two == nullptr) {
    return one == two;
  }
  return one->x == two->x && one->y == two->y && one->same_class(two->category, two->type, two->arity, two->punc);
}

// Drops back pointers that repeat an earlier one (removeRedundantBPs).
void remove_redundant(ChartItem& parent) {
  std::pmr::vector<BackPointer>& bps = parent.children;
  std::size_t kept = 0;
  for (std::size_t i = 0; i < bps.size(); ++i) {
    bool repeated = false;
    for (std::size_t j = 0; j < kept && !repeated; ++j) {
      repeated = bps[j].rule == bps[i].rule && same_item(bps[j].left, bps[i].left) &&
                 same_item(bps[j].right, bps[i].right);
    }
    if (!repeated) {
      bps[kept++] = bps[i];
    }
  }
  bps.resize(kept);
}

// The item a node of a derivation stands for in its cell (Chart.fromTree).
ChartItem* item_of(const Tree& tree, const Cell& cell) {
  const Rule& rule = tree.rule.value();
  if (!rule.is_binary()) {
    return cell.find(tree.category, rule.type, 0, Punctuation::None);
  }
  if (rule.type == RuleType::FW_PUNCT) {
    return cell.find(tree.category, tree.right->type, tree.right->arity, Punctuation::FW);
  }
  if (rule.type == RuleType::BW_PUNCT) {
    return cell.find(tree.category, tree.left->type, tree.left->arity, Punctuation::BW);
  }
  if (rule.type == RuleType::FW_CONJOIN) {
    return cell.find(tree.category, tree.right->type, tree.right->arity, Punctuation::None);
  }
  if (rule.type == RuleType::BW_CONJOIN && grammar::is_type_raising(tree.right->type)) {
    return cell.find(tree.category, tree.left->type, tree.left->arity, Punctuation::None);
  }
  return cell.find(tree.category, rule.type, rule.arity, Punctuation::None);
}

// Enters a derivation bottom up; false when a node has no item to stand on.
bool add_derivation(Chart& chart, const Tree& tree) {
  const Rule& rule = tree.rule.value();
  if (tree.x == tree.y && !tree.left->left) {
    Cell& cell = chart.ensure_cell(tree.x, tree.y);
    if (cell.find(rule.a, rule.type, 0, Punctuation::None) == nullptr) {
      cell.add(chart.lexical_item(cell, rule));
    }
    return true;
  }
  if (!add_derivation(chart, *tree.left) || (tree.right && !add_derivation(chart, *tree.right))) {
    return false;
  }
  Cell& cell = chart.ensure_cell(tree.x, tree.y);
  ChartItem* left = item_of(*tree.left, *chart.cell(tree.left->x, tree.left->y));
  if (left == nullptr) {
    return false;
  }
  ChartItem* parent = nullptr;
  if (tree.right) {
    ChartItem* right = item_of(*tree.right, *chart.cell(tree.right->x, tree.right->y));
    if (right == nullptr) {
      return false;
    }
    parent = chart.add_binary(cell, rule, *left, *right);
  } else {
    parent = cell.find(rule.a, rule.type, 0, Punctuation::None);
    if (parent == nullptr) {
      parent = cell.add(chart.new_item(cell, rule.a, rule.type, 0));
    }
    parent->children.push_back(BackPointer{rule, left, nullptr});
  }
  remove_redundant(*parent);
  return true;
}

}  // namespace

void InductionParser::from_auto(Chart& chart) {
  const data::Sentence& sentence = chart.sentence();
  std::vector<std::string> derivations;
  if (sentence.auto_parse) {
    derivations.push_back(*sentence.auto_parse);
  }
  if (sentence.json && sentence.json->syn_pars) {
    for (const data::JsonParse& parse : *sentence.json->syn_pars) {
      derivations.push_back(parse.syn_par.value());
    }
  }
  chart.top = nullptr;
  chart.parses = 0;
  for (const std::string& derivation : derivations) {
    const std::unique_ptr<Tree> tree = tree_from_auto(derivation, *grammar_);
    if (!add_derivation(chart, *tree)) {
      return;  // skipped, as in the reference
    }
  }
  Cell* cell = chart.length() > 0 ? chart.cell(0, chart.length() - 1) : nullptr;
  if (cell == nullptr) {
    throw grammar::ParseFailure("No derivation spans the sentence");
  }
  ChartItem* top = nullptr;
  for (ChartItem* child : cell->values()) {
    const Rule rule = grammar::create_unary_induction_rule(*grammar_, ccg::Category(ccg::atom::TOP),
                                                           grammar_->category(child->category));
    if (top == nullptr) {
      top = chart.new_item(*cell, rule.a, rule.type, 0);
    }
    top->children.push_back(BackPointer{rule, child, nullptr});
  }
  if (top == nullptr) {
    throw grammar::ParseFailure("No derivation spans the sentence");
  }
  remove_redundant(*top);
  chart.top = cell->add(top);
  chart.parses = static_cast<double>(derivations.size());
}

void InductionParser::cyk(Chart& chart) {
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
  if (const std::optional<grammar::CategorySet> fixed = grammar_->manual_category_set(token)) {
    // A word of the manual lexicon: its categories, over a terminal of its own.
    const std::int64_t terminal = grammar_->manual_terminal(token);
    for (const ccg::Category& category : *fixed) {
      if (const std::optional<Rule> rule =
              grammar_->get_rule(grammar_->nt(category), terminal, RuleType::PRODUCTION, true)) {
        rules.insert(*rule);
      }
    }
  } else if (token.categories() && !token.categories()->empty()) {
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
  if (rules.empty() || left.empty() || right.empty()) {
    return;
  }
  // The items of one side share their category.
  const bool b_modifier = grammar_->category(left.front()->category).modifier;
  const bool d_modifier = grammar_->category(right.front()->category).modifier;
  for (const Rule& rule : rules) {
    if (c.hard_entity_n_constraints && chart.full_entity(cell.x, cell.y) &&
        !ccg::is_n(grammar_->find_category(rule.a))) {
      continue;
    }
    if (test_ && !grammar_->required_rules.contains(rule)) {
      continue;
    }
    for (ChartItem* b : left) {
      for (ChartItem* d : right) {
        if (grammar::within_parsing_power(action_, b->type, b_modifier, d->type, d_modifier, rule.type) &&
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

// S, or S|N and S|NP when TOP may rewrite to complex categories.
bool sentence_category(const ccg::Category& category, bool complex_top) {
  return ccg::is_s(category) || (complex_top && category.direction() != ccg::Direction::None &&
                                 ccg::is_s(category.result()) &&
                                 (ccg::is_n(category.argument()) || ccg::is_np(category.argument())));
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

void induce_from_trees(grammar::Grammar& grammar, data::Sentences& corpus, Action action) {
  const config::Configuration& c = grammar.configuration();
  InductionParser parser(grammar, action);
  corpus.reset_index();
  while (const data::Sentence* sentence = corpus.next()) {
    Chart chart(*sentence, grammar);
    parser.parse(chart);
    const int n = chart.length();
    // What every span can be, modifiers and type-raised categories aside.
    std::vector<grammar::CategorySet> spans(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
    const auto at = [&](int i, int j) -> grammar::CategorySet& {
      return spans[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)];
    };
    for (int i = 0; i < n; ++i) {
      for (int j = i; j < n; ++j) {
        const Cell* cell = chart.cell(i, j);
        if (cell == nullptr) {
          continue;
        }
        for (const ChartItem* item : cell->values()) {
          const ccg::Category* category =
              item->type == RuleType::TYPE_TOP ? nullptr : grammar.find_category(item->category);
          if (category != nullptr && !category->modifier && !grammar::is_type_raising(item->type)) {
            at(i, j).insert(*category);
          }
        }
      }
    }
    for (int i = 0; i < n - 2; ++i) {
      for (int j = i + 1; j < n - 1; ++j) {
        for (int k = j + 1; k < n; ++k) {
          for (const ccg::Category& a : at(i, i)) {
            if (grammar.manual_categories(sentence->get(i)) == nullptr && a.direction() == ccg::Direction::FW &&
                at(i + 1, j).contains(a.argument())) {
              for (const ccg::Category& extra : at(j + 1, k)) {
                if (grammar::ok_argument(c, a.result(), extra)) {
                  grammar.new_lex_cats()[sentence->tag(i)].insert(a.result().forward(extra).forward(a.argument()));
                }
              }
            }
          }
          for (const ccg::Category& b : at(k, k)) {
            if (grammar.manual_categories(sentence->get(k)) == nullptr && b.direction() == ccg::Direction::BW &&
                at(j, k - 1).contains(b.argument())) {
              for (const ccg::Category& extra : at(i, j - 1)) {
                if (grammar::ok_argument(c, b.result(), extra)) {
                  grammar.new_lex_cats()[sentence->tag(k)].insert(
                      b.result().backward(extra).backward(b.argument()));
                }
              }
            }
          }
        }
      }
    }
  }
  corpus.reset_index();
}

Charts parse_corpus(config::Configuration& configuration, grammar::Grammar& grammar, data::Sentences& corpus,
                    Action action) {
  ContextBuilder contexts(grammar, false);
  return parse_corpus(configuration, grammar, corpus, action, contexts);
}

Charts parse_corpus(config::Configuration& configuration, grammar::Grammar& grammar, data::Sentences& corpus,
                    Action action, ContextBuilder& contexts, util::ThreadPool* pool) {
  configuration.complex_args = false;
  grammar.first_prepare = false;
  util::ThreadPool alone(1);
  if (pool == nullptr) {
    pool = &alone;
  }
  const auto threads = static_cast<std::size_t>(pool->size());
  // One thread parses with the grammar itself, several with a copy each.
  std::vector<std::unique_ptr<grammar::Grammar>> copies;
  std::vector<std::unique_ptr<InductionParser>> parsers;
  for (std::size_t worker = 0; worker < threads; ++worker) {
    if (threads > 1) {
      copies.push_back(std::make_unique<grammar::Grammar>(grammar));
      copies.back()->track_new_categories();
    }
    parsers.push_back(std::make_unique<InductionParser>(threads > 1 ? *copies.back() : grammar, action));
  }
  const bool test = parsers.front()->test();
  contexts.set_test(test);

  // The sentences of the lengths the corpus was asked for.
  std::vector<const data::Sentence*> sentences;
  corpus.reset_index();
  while (const data::Sentence* sentence = corpus.next()) {
    sentences.push_back(sentence);
  }
  Charts charts;
  const std::size_t round = threads * 16;
  Charts parsed;
  for (std::size_t first = 0; first < sentences.size(); first += round) {
    const std::size_t n = std::min(round, sentences.size() - first);
    parsed.clear();
    parsed.resize(n);
    pool->run(n, [&](std::size_t index, int worker) {
      const auto w = static_cast<std::size_t>(worker);
      auto chart = std::make_unique<Chart>(*sentences[first + index], threads > 1 ? *copies[w] : grammar);
      parsers[w]->parse(*chart);
      chart->count_forest(test);
      parsed[index] = std::move(chart);
    });
    for (const auto& copy : copies) {
      grammar.adopt_categories(*copy);
    }
    for (auto& chart : parsed) {
      if (chart->success()) {
        chart->rebind(grammar);
        chart->trim_forest(contexts);
        chart->compact();
        charts.push_back(std::move(chart));
      }
    }
  }
  for (const auto& copy : copies) {
    grammar.merge(*copy);
  }
  corpus.reset_index();
  return charts;
}

}  // namespace ccgi::parser
