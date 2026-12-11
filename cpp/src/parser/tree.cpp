#include "ccgi/parser/tree.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "ccgi/data/auto_format.hpp"
#include "ccgi/data/sentence.hpp"
#include "ccgi/data/tagset.hpp"
#include "ccgi/grammar/combinator.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::parser {

using config::CoNLLDependency;
using grammar::Rule;
using grammar::RuleDirection;
using grammar::RuleType;

namespace {

// A node while the derivation is being read: its category is known before its rule.
struct Node {
  explicit Node(ccg::Category cat) : category(std::move(cat)) {}
  std::unique_ptr<Tree> tree = std::make_unique<Tree>();
  ccg::Category category;
  std::unique_ptr<Node> left;
  std::unique_ptr<Node> right;
};

int head_index(const Rule& rule, const Tree& left, const Tree& right) {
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
  return head;
}

// "(<", the text of a node, ">)" and ")" in the order of the derivation.
std::vector<std::string> tokens(std::string_view derivation) {
  std::vector<std::string> pieces;
  std::size_t from = 0;
  while (from < derivation.size()) {
    const std::size_t open = derivation.find("(<", from);
    const std::size_t close = derivation.find(">)", from);
    const std::size_t next = std::min(open, close);
    if (next == std::string_view::npos) {
      pieces.emplace_back(derivation.substr(from));
      break;
    }
    pieces.emplace_back(derivation.substr(from, next - from));
    pieces.emplace_back(derivation.substr(next, 2));
    from = next + 2;
  }
  std::vector<std::string> result;
  for (const std::string& piece : pieces) {
    std::string text(util::java_trim(piece));
    if (text.empty()) {
      continue;
    }
    if (text.find_first_not_of(") \t\n\x0B\f\r*") == std::string::npos) {
      // Closing brackets, one token each.
      for (const char ch : text) {
        if (ch == ')' || ch == '*') {
          result.emplace_back(1, ch);
        }
      }
    } else {
      if (text.back() == '>') {
        text.pop_back();
      }
      result.push_back(std::move(text));
    }
  }
  return result;
}

// Spans, rules and heads of the inner nodes, bottom up (assignIndexAndRule).
std::unique_ptr<Tree> finish(Node& node, grammar::Grammar& grammar) {
  Tree& tree = *node.tree;
  if (tree.x != -1) {
    return std::move(node.tree);
  }
  if (!node.left) {
    throw grammar::ParseFailure("Derivation with a node without children");
  }
  tree.left = finish(*node.left, grammar);
  tree.x = tree.left->x;
  if (node.right) {
    tree.right = finish(*node.right, grammar);
    tree.y = tree.right->y;
    tree.rule = grammar::create_supervised_rule(grammar, node.category, node.left->category, node.right->category);
    tree.head_index = head_index(*tree.rule, *tree.left, *tree.right);
  } else {
    tree.y = tree.left->y;
    tree.rule = grammar::create_unary_induction_rule(grammar, node.category, node.left->category);
    tree.head_index = tree.left->head_index;
  }
  tree.category = tree.rule->a;
  const RuleType rule_type = tree.rule->type;
  if (rule_type == RuleType::FW_PUNCT || rule_type == RuleType::FW_CONJOIN) {
    tree.type = tree.right->type;
    tree.arity = tree.right->arity;
  } else if (rule_type == RuleType::BW_PUNCT ||
             (rule_type == RuleType::BW_CONJOIN && grammar::is_type_raising(tree.left->type))) {
    tree.type = tree.left->type;
    tree.arity = tree.left->arity;
  } else {
    tree.type = rule_type;
    if (tree.rule->is_binary()) {
      tree.arity = tree.rule->arity;
    }
  }
  return std::move(node.tree);
}

}  // namespace

std::string Tree::to_string(const grammar::Grammar& grammar) const {
  std::string text = " ( " + grammar.pretty(category) + "|" + std::string(grammar::to_string(type)) + "|" +
                     std::to_string(arity);
  if (left) {
    text += left->to_string(grammar);
  }
  if (right) {
    text += right->to_string(grammar);
  }
  return text + " ) ";
}

std::unique_ptr<Tree> tree_from_auto(std::string_view derivation, grammar::Grammar& grammar) {
  const config::Configuration& c = grammar.configuration();
  data::Tagset& tagset = grammar.tagset();
  const std::vector<std::string> tags = data::auto_to_tags(derivation, c.auto_type);
  const std::vector<std::string> words = data::auto_to_words(derivation, c.auto_type);
  const data::Sentence sentence =
      data::sentence_from_auto(derivation, data::ReadContext{c, tagset, grammar.words(), &grammar});
  const std::vector<std::string> split = tokens(derivation);

  std::vector<std::unique_ptr<Node>> stack;
  std::size_t word = 0;
  for (std::size_t i = 0; i < split.size(); ++i) {
    if (split[i] == "(<") {
      ++i;
      const std::vector<std::string> fields = util::java_split_whitespace(split.at(i));
      std::optional<ccg::Category> category = grammar.parse(fields.at(1));
      if (!category) {
        throw grammar::ParseFailure("Cannot parse:" + fields.at(1));
      }
      auto node = std::make_unique<Node>(*category);
      const std::int64_t id = grammar.nt_recursively(*category);
      if (fields[0] != "T") {
        Tree& tree = *node->tree;
        tree.x = static_cast<int>(word);
        tree.y = tree.x;
        const std::string& tag = tags.at(word);
        // A category the tag set uses for punctuation becomes punctuation.
        if (tagset.is_punctuation(tagset.intern(tag)) && category->direction() == ccg::Direction::None &&
            !grammar.atoms().is_punctuation(category->atom()) && !ccg::is_atomic(*category)) {
          grammar.atoms().add_punctuation(category->atom());
        }
        if (c.source == config::Training::supervised) {
          if (tag == "CD" || tag == "NUM") {
            // Numbers are known by their shape and, for coverage, by their tag.
            static_cast<void>(
                grammar.create_rule(id, grammar.lex(data::Tagset::convert_number(words.at(word))), RuleType::PRODUCTION));
            tree.rule = grammar.create_rule(id, grammar.lex(tag), RuleType::PRODUCTION);
          } else {
            tree.rule = grammar.create_rule(
                id,
                sentence.get(static_cast<int>(word))
                    .word_or_tag(grammar.learned_words, grammar.words(), tagset, c.tag_type),
                RuleType::PRODUCTION);
          }
        } else {
          tree.rule = grammar.create_rule(id, grammar.lex(tag), RuleType::PRODUCTION);
        }
        const Rule& rule = tree.rule.value();
        tree.category = rule.a;
        tree.type = rule.type;
        tree.head_index = tree.x;
        tree.left = std::make_unique<Tree>();
        tree.left->category = rule.b;
        tree.left->head_index = tree.x;
        tree.left->type = RuleType::LEX;
        ++word;
      }
      stack.push_back(std::move(node));
    } else if (split[i] == ")" || split[i] == ">)") {
      if (i + 1 < split.size()) {
        if (stack.size() < 2) {
          throw grammar::ParseFailure("Unbalanced derivation: " + std::string(derivation));
        }
        std::unique_ptr<Node> child = std::move(stack.back());
        stack.pop_back();
        Node& parent = *stack.back();
        (parent.left ? parent.right : parent.left) = std::move(child);
      }
    }
  }
  if (stack.empty()) {
    throw grammar::ParseFailure("Empty derivation");
  }
  return finish(*stack.back(), grammar);
}

void compute_conll_heads(Tree& tree, CoNLLDependency style) {
  if (!tree.left) {
    return;
  }
  if (!tree.right) {
    tree.head_index = tree.left->head_index;
    return;
  }
  compute_conll_heads(*tree.left, style);
  compute_conll_heads(*tree.right, style);
  const Rule& rule = tree.rule.value();
  switch (rule.type) {
    case RuleType::BW_CONJOIN:
      if (style == CoNLLDependency::X1_CC___CC_X2 || style == CoNLLDependency::X1_CC___X1_X2 ||
          style == CoNLLDependency::X1_X2___X2_CC) {
        tree.head_index = tree.left->head_index;
        return;
      }
      if (style == CoNLLDependency::X2_X1___X2_CC || style == CoNLLDependency::CC_X1___CC_X2) {
        tree.head_index = tree.right->head_index;
        return;
      }
      break;
    case RuleType::FW_CONJOIN:
      if (style == CoNLLDependency::CC_X1___CC_X2) {
        tree.head_index = tree.left->head_index;
        return;
      }
      if (style != CoNLLDependency::None) {
        tree.head_index = tree.right->head_index;
        return;
      }
      break;
    case RuleType::FW_APPLY:
    case RuleType::FW_COMPOSE:
    case RuleType::FW_XCOMPOSE:
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
    case RuleType::FW_4_COMPOSE:
      if (grammar::is_type_raising(tree.left->type)) {
        tree.head_index = tree.right->head_index;
        return;
      }
      break;
    case RuleType::BW_APPLY:
    case RuleType::BW_COMPOSE:
    case RuleType::BW_XCOMPOSE:
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
    case RuleType::BW_4_COMPOSE:
      if (grammar::is_type_raising(tree.right->type)) {
        tree.head_index = tree.left->head_index;
        return;
      }
      break;
    default:
      break;
  }
  tree.head_index = rule.head == RuleDirection::Right ? tree.right->head_index : tree.left->head_index;
}

}  // namespace ccgi::parser
