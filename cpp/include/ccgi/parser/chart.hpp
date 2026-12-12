#pragma once

// The packed parse forest of one sentence (CCGInduction.parser.Chart,
// CoarseToFineChart, Cell, ChartItem, BackPointer, Punctuation).
//
// Everything a chart holds lives in a memory arena of its own: items are
// never freed one by one, the whole forest goes when the chart does.

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <string_view>
#include <vector>

#include "ccgi/data/sentence.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/grammar/rule.hpp"

namespace ccgi::parser {

/// Whether a constituent has absorbed punctuation, and on which side.
enum class Punctuation { None, FW, BW };
[[nodiscard]] std::string_view to_string(Punctuation value) noexcept;

struct ChartItem;

/// One way of building an item: a rule and the items it was applied to.
struct BackPointer {
  grammar::Rule rule;
  ChartItem* left = nullptr;
  ChartItem* right = nullptr;  // null for unary rules
  // What the model generates for this step; ids the model assigns when the
  // forest is cleaned (ArgumentBackPointer).
  std::int64_t type = 0;        // lexical, unary, or the side of the head
  std::int64_t combinator = 0;  // the kind of rule
  std::int64_t y = 0;           // the argument or modifier category
  [[nodiscard]] bool is_unary() const noexcept { return right == nullptr; }
};

/// An equivalence class of constituents over a span: the category together
/// with what the normal form needs to know about how it was built.
struct ChartItem {
  ChartItem(std::int64_t category_id, grammar::RuleType rule_type, int composition_arity, Punctuation punctuation,
            int first, int last, std::pmr::memory_resource* memory)
      : category(category_id), x(first), y(last), type(rule_type), arity(composition_arity), punc(punctuation),
        children(memory) {}

  std::int64_t category;
  int x;
  int y;
  grammar::RuleType type;
  int arity;
  Punctuation punc;
  bool used = false;
  int parents = 0;
  int seen_parents = 0;
  double parses = 0;          // number of derivations below this item
  double outside_parses = 0;  // number of derivations around it
  // Inside and outside log probabilities of the current pass over the chart.
  double alpha = -std::numeric_limits<double>::infinity();
  double beta = -std::numeric_limits<double>::infinity();
  bool computed_probability = false;
  bool computed_counts = false;
  std::pmr::vector<BackPointer> children;

  /// ChartItem.equals for two items of the same cell.
  [[nodiscard]] bool same_class(std::int64_t other_category, grammar::RuleType other_type, int other_arity,
                                Punctuation other_punc) const noexcept {
    return category == other_category && type == other_type && arity == other_arity && punc == other_punc;
  }
};

/// The items over one span, by category.
class Cell {
 public:
  using Items = std::pmr::vector<ChartItem*>;

  Cell(int first, int last, std::pmr::memory_resource* memory) : x(first), y(last), cats_(memory) {}

  int x;
  int y;

  [[nodiscard]] const std::pmr::map<std::int64_t, Items>& cats() const noexcept { return cats_; }
  /// Every item of the cell, as it is now.
  [[nodiscard]] std::vector<ChartItem*> values() const;
  [[nodiscard]] bool empty() const noexcept { return cats_.empty(); }
  [[nodiscard]] bool contains(std::int64_t category) const { return cats_.contains(category); }
  [[nodiscard]] ChartItem* find(std::int64_t category, grammar::RuleType type, int arity,
                                Punctuation punc) const;
  /// Adds the item unless the cell has an equal one; returns the one it has.
  ChartItem* add(ChartItem* item);
  /// The item of that class, made by make() when the cell has none: one lookup
  /// where find() and add() take three.
  template <typename Make>
  ChartItem* find_or_add(std::int64_t category, grammar::RuleType type, int arity, Punctuation punc, Make&& make) {
    Items& items = cats_[category];
    for (ChartItem* item : items) {
      if (item->same_class(category, type, arity, punc)) {
        return item;
      }
    }
    ChartItem* item = make();
    items.push_back(item);
    return item;
  }
  void remove_unused();
  /// The items of a category, in their order; made when the cell has none.
  Items& items_of(std::int64_t category) { return cats_[category]; }

 private:
  std::pmr::map<std::int64_t, Items> cats_;
};

/// What a model does with the back pointers of the forest that is kept
/// (Model.buildUnaryContext, buildBinaryContext): by default the rule and
/// its children are recorded as valid in the grammar when training.
class Chart;

class ContextBuilder {
 public:
  ContextBuilder(grammar::Grammar& grammar, bool test) : grammar_(&grammar), test_(test) {}
  virtual ~ContextBuilder() = default;
  virtual void build_unary_context(Chart& chart, ChartItem& parent, BackPointer& back_pointer);
  virtual void build_binary_context(Chart& chart, ChartItem& parent, BackPointer& back_pointer);

  /// When testing, the grammar and the model are left as they are.
  [[nodiscard]] bool test() const noexcept { return test_; }
  void set_test(bool test) noexcept { test_ = test; }

 protected:
  grammar::Grammar* grammar_;
  bool test_;
};

class Chart {
 public:
  /// The sentence must outlive the chart.
  Chart(const data::Sentence& sentence, grammar::Grammar& grammar);
  Chart(const Chart&) = delete;
  Chart& operator=(const Chart&) = delete;

  [[nodiscard]] const data::Sentence& sentence() const noexcept { return *sentence_; }
  [[nodiscard]] int id() const noexcept { return sentence_->id; }
  [[nodiscard]] int length() const noexcept { return length_; }
  /// Ids of the tags and of the words (or UNK:tag) of the sentence.
  [[nodiscard]] const std::vector<std::int64_t>& tags() const noexcept { return tags_; }
  [[nodiscard]] const std::vector<std::int64_t>& words() const noexcept { return words_; }

  ChartItem* top = nullptr;  // TOP
  double parses = 0;
  double likelihood = -std::numeric_limits<double>::infinity();  // log, of the last inside pass
  [[nodiscard]] bool success() const noexcept { return top != nullptr; }

  // ---- cells
  /// Creates the (empty) cell of a span.
  Cell& new_cell(int i, int j);
  /// The cell of a span, created when it is not there yet.
  Cell& ensure_cell(int i, int j);
  [[nodiscard]] Cell* cell(int i, int j) const { return cells_.empty() ? nullptr : cells_[index(i, j)]; }
  /// False once the forest was dropped because the sentence did not parse.
  [[nodiscard]] bool has_cells() const noexcept { return !cells_.empty(); }

  // ---- items
  /// A new item that is in no cell yet.
  ChartItem* new_item(const Cell& cell, std::int64_t category, grammar::RuleType type, int arity,
                      Punctuation punc = Punctuation::None);
  /// The item for parent -> left right in the cell, with that way of
  /// building it (Cell.addCat).
  ChartItem* add_binary(Cell& cell, const grammar::Rule& rule, ChartItem& left, ChartItem& right);
  /// category -> tag: the item of a lexical category over its leaf
  /// (Grammar.LexChartItem). Not added to the cell.
  ChartItem* lexical_item(const Cell& cell, const grammar::Rule& rule);

  // ---- constraints on spans
  /// False for a span that would bracket two adjacent punctuation marks.
  [[nodiscard]] bool punctuation_bracketing(int left, int right) const;
  /// Does the span cross a named entity?
  [[nodiscard]] bool crossing_brackets(int x, int y) const { return crossing_entity_[index(x, y)]; }
  /// Is the span exactly a named entity?
  [[nodiscard]] bool full_entity(int x, int y) const { return entity_[index(x, y)]; }

  /// Keeps what TOP can reach and drops the rest; drops everything when the
  /// sentence did not parse (CoarseToFineChart.cleanForest).
  void clean_forest(bool test, ContextBuilder& contexts);
  /// The two halves of clean_forest. count_forest touches nothing but the
  /// chart, so charts can be parsed and counted side by side, each with a
  /// grammar of its thread; trim_forest then shows the forest to the model
  /// and the grammar the charts share.
  void count_forest(bool test);
  void trim_forest(ContextBuilder& contexts);
  /// Moves what trim_forest kept into memory of its size and gives back the
  /// rest: the items the forest dropped and what the vectors outgrew stay in
  /// the arena otherwise, for as long as the chart lives. Items and cells get
  /// new addresses.
  void compact();
  /// The grammar the chart belongs to from now on: the one a thread-local
  /// copy was merged into.
  void rebind(grammar::Grammar& grammar) noexcept { grammar_ = &grammar; }
  /// Another tag and word for a position (TagMapper swaps them in and out).
  void set_token(int position, std::int64_t tag, std::int64_t word) {
    tags_.at(static_cast<std::size_t>(position)) = tag;
    words_.at(static_cast<std::size_t>(position)) = word;
  }

 private:
  [[nodiscard]] std::size_t index(int i, int j) const {
    return static_cast<std::size_t>(i) * static_cast<std::size_t>(length_) + static_cast<std::size_t>(j);
  }
  void compute_spans();
  void parent_count(ChartItem& item);
  void outside_parses(ChartItem& item);
  void trim(ChartItem& item, ContextBuilder& contexts);

  const data::Sentence* sentence_;
  grammar::Grammar* grammar_;
  int length_;
  std::unique_ptr<std::pmr::monotonic_buffer_resource> memory_;
  std::vector<Cell*> cells_;
  std::vector<std::int64_t> tags_;
  std::vector<std::int64_t> words_;
  int punctuated_length_ = 0;
  std::vector<bool> disallowed_;  // by position in the sentence with punctuation
  std::vector<bool> crossing_entity_;
  std::vector<bool> entity_;
};

}  // namespace ccgi::parser
