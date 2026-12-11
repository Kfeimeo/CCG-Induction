#include "ccgi/models/k_best.hpp"

#include <cstddef>
#include <exception>
#include <unordered_map>
#include <utility>

#include "ccgi/math/log.hpp"
#include "ccgi/parser/dependencies.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::models {

using grammar::RuleDirection;
using grammar::RuleType;
using parser::BackPointer;
using parser::ChartItem;
using parser::Tree;

namespace {

// One derivation of an item: a way of building it from the i-th best
// derivation of its left child and the j-th best of its right one.
struct Entry {
  double prob = 0;
  const BackPointer* bp = nullptr;
  int i = 0;
  int j = 0;
  friend bool operator==(const Entry&, const Entry&) = default;
};

struct State {
  bool started = false;
  std::vector<Entry> best;      // found so far, in order
  std::vector<Entry> frontier;  // candidates for the next one
};

// Lazy k-best: the derivations of an item are found one by one, each
// asking its children for only as many of theirs as it needs.
class Search {
 public:
  Search(const Model& model, const parser::Chart& chart) : model_(&model), chart_(&chart) {}

  // log P of the index-th best derivation of the item, if there are that many.
  std::optional<double> get(const ChartItem& item, int index) {
    if (item.children.empty()) {
      // The tag or word under a lexical category.
      return index == 0 ? std::optional<double>(0.0) : std::nullopt;
    }
    State& state = states_[&item];
    const auto wanted = static_cast<std::size_t>(index);
    if (!state.started) {
      state.started = true;
      for (const BackPointer& bp : item.children) {
        const std::optional<double> left = get(*bp.left, 0);
        if (!left) {
          continue;
        }
        double p = *left;
        if (!bp.is_unary()) {
          const std::optional<double> right = get(*bp.right, 0);
          if (!right) {
            continue;
          }
          p += *right;
        }
        state.frontier.push_back(Entry{p + model_->prob(*chart_, item, bp), &bp, 0, 0});
      }
    }
    while (!state.frontier.empty() && state.best.size() <= wanted) {
      std::size_t top = 0;
      for (std::size_t n = 1; n < state.frontier.size(); ++n) {
        if (state.frontier[n].prob > state.frontier[top].prob) {
          top = n;
        }
      }
      const Entry entry = state.frontier[top];
      state.frontier.erase(state.frontier.begin() + static_cast<std::ptrdiff_t>(top));
      state.best.push_back(entry);
      // Its neighbours: the next derivation of either child.
      const double p = model_->prob(*chart_, item, *entry.bp);
      if (entry.bp->is_unary()) {
        if (const std::optional<double> left = get(*entry.bp->left, entry.i + 1)) {
          push(state, Entry{*left + p, entry.bp, entry.i + 1, 0});
        }
      } else {
        const std::optional<double> left = get(*entry.bp->left, entry.i);
        const std::optional<double> next_right = get(*entry.bp->right, entry.j + 1);
        if (left && next_right) {
          push(state, Entry{*left + *next_right + p, entry.bp, entry.i, entry.j + 1});
        }
        const std::optional<double> next_left = get(*entry.bp->left, entry.i + 1);
        const std::optional<double> right = get(*entry.bp->right, entry.j);
        if (next_left && right) {
          push(state, Entry{*next_left + *right + p, entry.bp, entry.i + 1, entry.j});
        }
      }
    }
    return state.best.size() > wanted ? std::optional<double>(state.best[wanted].prob) : std::nullopt;
  }

  // The index-th best derivation as a tree; after get() found it.
  std::unique_ptr<Tree> tree(const ChartItem& item, int index) const {
    auto result = std::make_unique<Tree>();
    if (item.children.empty()) {
      result->category = item.category;
      result->head_index = item.x;
      result->type = RuleType::LEX;
      result->prob = math::log::kOne;
      return result;
    }
    const Entry& entry = states_.at(&item).best.at(static_cast<std::size_t>(index));
    const grammar::Rule& rule = entry.bp->rule;
    result->rule = rule;
    result->category = rule.a;
    result->prob = entry.prob;
    result->left = tree(*entry.bp->left, entry.i);
    if (entry.bp->is_unary()) {
      result->type = rule.type;
      result->head_index = result->left->head_index;
    } else {
      result->right = tree(*entry.bp->right, entry.j);
      const Tree& left = *result->left;
      const Tree& right = *result->right;
      // Punctuation and conjunctions are invisible to the normal form.
      if (rule.type == RuleType::FW_PUNCT || rule.type == RuleType::FW_CONJOIN) {
        result->type = right.type;
      } else if (rule.type == RuleType::BW_PUNCT ||
                 (rule.type == RuleType::BW_CONJOIN && grammar::is_type_raising(left.type))) {
        result->type = left.type;
      } else {
        result->type = rule.type;
      }
      result->arity = rule.arity;
      int head = rule.head == RuleDirection::Right ? right.head_index : left.head_index;
      // A type-raised functor passes the head on to its argument.
      if (rule.head == RuleDirection::Left && grammar::is_type_raising(left.type)) {
        head = right.head_index;
      }
      if (rule.head == RuleDirection::Right && grammar::is_type_raising(right.type)) {
        head = left.head_index;
      }
      if (rule.type == RuleType::BW_CONJOIN) {
        head = left.head_index;
      } else if (rule.type == RuleType::FW_CONJOIN) {
        head = right.head_index;
      }
      result->head_index = head;
    }
    result->x = item.x;
    result->y = item.y;
    return result;
  }

 private:
  static void push(State& state, const Entry& entry) {
    for (const Entry& other : state.frontier) {
      if (other == entry) {
        return;
      }
    }
    state.frontier.push_back(entry);
  }

  const Model* model_;
  const parser::Chart* chart_;
  std::unordered_map<const ChartItem*, State> states_;
};

std::string replace_all(std::string text, std::string_view from, std::string_view to) {
  for (std::size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
    text.replace(at, from.size(), to);
  }
  return text;
}

// The name of a combinator in the derivations of C&C.
std::string_view candc_operation(RuleType type) {
  switch (type) {
    case RuleType::TYPE_CHANGE:
      return "lex";
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
      return "gbc";
    case RuleType::BW_APPLY:
    case RuleType::BW_CONJOIN:
      return "ba";
    case RuleType::BW_COMPOSE:
      return "bc";
    case RuleType::BW_PUNCT:
      return "rp";
    case RuleType::BW_TYPERAISE:
    case RuleType::FW_TYPERAISE:
      return "tr";
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
      return "gfc";
    case RuleType::FW_APPLY:
      return "fa";
    case RuleType::FW_COMPOSE:
      return "fc";
    case RuleType::FW_CONJOIN:
      return "conj";
    case RuleType::FW_PUNCT:
      return "lp";
    case RuleType::BW_XCOMPOSE:
      return "bx";
    case RuleType::FW_XCOMPOSE:
      return "fx";
    default:
      throw grammar::ParseFailure("Invalid Option: " + std::string(grammar::to_string(type)));
  }
}

void auto_recurse(std::string& out, const Tree& tree, const data::Sentence& sentence,
                  const grammar::Grammar& grammar) {
  if (!tree.left) {
    return;
  }
  const config::Configuration& c = grammar.configuration();
  const bool candc = c.auto_type == config::AutoType::CANDC;
  const bool lexical = !tree.left->left;
  if (lexical) {
    const data::LexicalToken& token = sentence.get(tree.x);
    const std::string category = replace_all(replace_all(grammar.pretty(tree.category), "\\.", "\\"), "/.", "/");
    const std::string word = grammar.words().word(token.raw_word());
    const std::string tag = grammar.tagset().name(token.tag(c.tag_type));
    if (!tree.ccgcat) {
      throw grammar::ParseFailure("A lexical category without its feature structure");
    }
    out += " (<L " + category + ' ';
    if (candc) {
      out += word + ' ' + grammar.words().word(token.lemma()) + ' ' + tag + " _ _ ";
    } else {
      out += tag + ' ' + tag + ' ' + word + ' ';
    }
    out += tree.ccgcat->cat_string_indexed() + '>';
  } else {
    out += " (<T " + replace_all(grammar.pretty(tree.category), ".", "");
    if (candc) {
      out += ' ';
      out += candc_operation(tree.rule.value().type);
    }
    if (!tree.right) {
      out += " 0 1>";
    } else {
      out += tree.rule.value().head == RuleDirection::Left ? " 0 2>" : " 1 2>";
    }
    auto_recurse(out, *tree.left, sentence, grammar);
  }
  if (tree.right) {
    auto_recurse(out, *tree.right, sentence, grammar);
  }
  out += ')';
}

}  // namespace

std::vector<std::unique_ptr<Tree>> k_best(const Model& model, const parser::Chart& chart, int k) {
  std::vector<std::unique_ptr<Tree>> trees;
  if (!chart.success()) {
    return trees;
  }
  Search search(model, chart);
  for (int index = 0; index < k && search.get(*chart.top, index); ++index) {
    trees.push_back(search.tree(*chart.top, index));
  }
  return trees;
}

std::string auto_string(const Tree& tree, const data::Sentence& sentence, const grammar::Grammar& grammar) {
  std::string out;
  auto_recurse(out, tree, sentence, grammar);
  return std::string(util::java_trim(out));
}

std::optional<std::string> viterbi(const Model& model, const parser::Chart& chart, data::Sentence& sentence, int k) {
  const grammar::Grammar& grammar = model.grammar();
  sentence.create_json(grammar.words(), grammar.tagset());
  data::JsonSentence& json = sentence.json.value();
  json.parses = chart.parses;
  json.syn_pars.emplace();
  try {
    for (const std::unique_ptr<Tree>& tree : k_best(model, chart, k)) {
      data::JsonParse parse;
      parse.score = tree->prob;
      parser::feature_structure(*tree, ccg::DepType::CCG, grammar);
      parse.syn_par = auto_string(*tree->left, sentence, grammar);  // without TOP
      parse.dep_parse.emplace();
      for (data::PargDep& dependency : parser::ccg_dependencies(*tree, sentence, grammar)) {
        parse.dep_parse->emplace_back(std::move(dependency));
      }
      if (grammar.configuration().conll_dependencies != config::CoNLLDependency::None) {
        parser::feature_structure(*tree, ccg::DepType::CoNLL, grammar);
        parse.conll_parse.emplace();
        for (data::CoNLLDep& dependency : parser::conll_dependencies(*tree->left, sentence, grammar)) {
          parse.conll_parse->emplace_back(std::move(dependency));
        }
      }
      json.syn_pars->push_back(std::move(parse));
    }
  } catch (const std::exception& error) {
    json.syn_pars.reset();
    return std::string(error.what());
  }
  return std::nullopt;
}

}  // namespace ccgi::models
