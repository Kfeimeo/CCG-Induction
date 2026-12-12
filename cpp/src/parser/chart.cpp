#include "ccgi/parser/chart.hpp"

#include <string>
#include <unordered_map>
#include <utility>

namespace ccgi::parser {

using grammar::RuleType;

std::string_view to_string(Punctuation value) noexcept {
  switch (value) {
    case Punctuation::None:
      return "None";
    case Punctuation::FW:
      return "FW";
    case Punctuation::BW:
      return "BW";
  }
  return "None";
}

// ---------------------------------------------------------------- Cell

std::vector<ChartItem*> Cell::values() const {
  std::vector<ChartItem*> all;
  for (const auto& [category, items] : cats_) {
    all.insert(all.end(), items.begin(), items.end());
  }
  return all;
}

ChartItem* Cell::find(std::int64_t category, RuleType type, int arity, Punctuation punc) const {
  const auto found = cats_.find(category);
  if (found == cats_.end()) {
    return nullptr;
  }
  for (ChartItem* item : found->second) {
    if (item->same_class(category, type, arity, punc)) {
      return item;
    }
  }
  return nullptr;
}

ChartItem* Cell::add(ChartItem* item) {
  if (item == nullptr) {
    throw grammar::ParseFailure("Adding Null chartitem");
  }
  if (ChartItem* present = find(item->category, item->type, item->arity, item->punc)) {
    return present;
  }
  cats_[item->category].push_back(item);
  return item;
}

void Cell::remove_unused() {
  for (auto entry = cats_.begin(); entry != cats_.end();) {
    std::erase_if(entry->second, [](const ChartItem* item) { return !item->used; });
    entry = entry->second.empty() ? cats_.erase(entry) : std::next(entry);
  }
}

// ---------------------------------------------------------------- ContextBuilder

void ContextBuilder::build_unary_context(Chart& /*chart*/, ChartItem& parent, BackPointer& back_pointer) {
  if (!test_) {
    grammar_->required_rules.insert(back_pointer.rule);
    grammar_->set_unary_check(parent.category, back_pointer.left->category, grammar::Valid::Valid);
  }
}

void ContextBuilder::build_binary_context(Chart& /*chart*/, ChartItem& /*parent*/, BackPointer& back_pointer) {
  if (!test_) {
    grammar_->required_rules.insert(back_pointer.rule);
    grammar_->set_combination(back_pointer.left->category, back_pointer.right->category, grammar::Valid::Valid);
  }
}

// ---------------------------------------------------------------- Chart

Chart::Chart(const data::Sentence& sentence, grammar::Grammar& grammar)
    : sentence_(&sentence),
      grammar_(&grammar),
      length_(sentence.length()),
      memory_(std::make_unique<std::pmr::monotonic_buffer_resource>()) {
  const config::Configuration& c = grammar.configuration();
  const auto n = static_cast<std::size_t>(length_);
  if (!c.ignore_punctuation) {
    compute_spans();
  }
  tags_.reserve(n);
  words_.reserve(n);
  for (int i = 0; i < length_; ++i) {
    const data::LexicalToken& token = sentence.get(i);
    tags_.push_back(grammar.lex(grammar.tagset().name(sentence.tag(i))));
    words_.push_back(token.word_or_tag(grammar.learned_words, grammar.words(), grammar.tagset(), c.tag_type));
  }

  // Named entities: runs of tokens with the same Freebase id.
  crossing_entity_.assign(n * n, false);
  entity_.assign(n * n, false);
  std::vector<std::pair<int, int>> entities;
  std::string previous;
  int start = -1;
  for (int i = 0; i < length_; ++i) {
    const std::string& fbid = sentence.get(i).fbid();
    if (previous.empty() && !fbid.empty()) {
      start = i;
    } else if (!previous.empty() && (fbid.empty() || previous != fbid)) {
      entities.emplace_back(start, i - 1);
      start = i;
    }
    previous = fbid;
  }
  if (!previous.empty()) {
    entities.emplace_back(start, length_ - 1);
  }
  if (entities.empty()) {
    return;
  }
  for (int s = 0; s < length_; ++s) {
    for (int x = 0; x < length_ - s; ++x) {
      const int y = x + s;
      for (const auto& [first, second] : entities) {
        if ((y > first && x < first && y < second) || (x > first && x <= second && y > second) || x == second ||
            y == first) {
          crossing_entity_[index(x, y)] = true;
        }
      }
    }
  }
  for (int s = 0; s < length_; ++s) {
    for (int x = 0; x < length_ - s; ++x) {
      const int y = x + s;
      for (const auto& [first, second] : entities) {
        if (first == x && second == y) {
          entity_[index(x, y)] = true;
          if (x < length_ - 1) {
            entity_[index(x + 1, y)] = false;
          }
          if (y > 0) {
            entity_[index(x, y - 1)] = false;
          }
        }
      }
    }
  }
}

void Chart::compute_spans() {
  const std::vector<data::Pos> tags = sentence_->tags_with_punct();
  punctuated_length_ = static_cast<int>(tags.size());
  const auto n = tags.size();
  disallowed_.assign(n * n, false);
  for (std::size_t i = 0; i + 1 < n; ++i) {
    if (grammar_->tagset().is_punctuation(tags[i]) && grammar_->tagset().is_punctuation(tags[i + 1])) {
      disallowed_[i * n + i + 1] = true;
    }
  }
}

bool Chart::punctuation_bracketing(int left, int right) const {
  if (grammar_->configuration().ignore_punctuation) {
    return true;
  }
  const auto n = static_cast<std::size_t>(punctuated_length_);
  return !disallowed_[static_cast<std::size_t>(left) * n + static_cast<std::size_t>(right)];
}

Cell& Chart::new_cell(int i, int j) {
  if (cells_.empty()) {
    cells_.assign(static_cast<std::size_t>(length_) * static_cast<std::size_t>(length_), nullptr);
  }
  std::pmr::polymorphic_allocator<> allocator(memory_.get());
  Cell* cell = allocator.new_object<Cell>(i, j, memory_.get());
  cells_[index(i, j)] = cell;
  return *cell;
}

Cell& Chart::ensure_cell(int i, int j) {
  Cell* present = cell(i, j);
  return present != nullptr ? *present : new_cell(i, j);
}

ChartItem* Chart::new_item(const Cell& cell, std::int64_t category, RuleType type, int arity, Punctuation punc) {
  std::pmr::polymorphic_allocator<> allocator(memory_.get());
  return allocator.new_object<ChartItem>(category, type, arity, punc, cell.x, cell.y, memory_.get());
}

ChartItem* Chart::add_binary(Cell& cell, const grammar::Rule& rule, ChartItem& left, ChartItem& right) {
  // What the normal form has to remember about the parent: punctuation and
  // conjunction pass on how the other child was built.
  RuleType type = rule.type;
  int arity = rule.arity;
  Punctuation punc = Punctuation::None;
  if (rule.type == RuleType::FW_PUNCT) {
    type = right.type;
    arity = right.arity;
    punc = Punctuation::FW;
  } else if (rule.type == RuleType::BW_PUNCT) {
    type = left.type;
    arity = left.arity;
    punc = Punctuation::BW;
  } else if (rule.type == RuleType::FW_CONJOIN) {
    type = right.type;
    arity = right.arity;
  } else if (rule.type == RuleType::BW_CONJOIN && grammar::is_type_raising(left.type)) {
    type = left.type;
    arity = left.arity;
  }
  ChartItem* parent =
      cell.find_or_add(rule.a, type, arity, punc, [&] { return new_item(cell, rule.a, type, arity, punc); });
  parent->children.push_back(BackPointer{rule, &left, &right});
  parent->parses += left.parses * right.parses;
  return parent;
}

ChartItem* Chart::lexical_item(const Cell& cell, const grammar::Rule& rule) {
  ChartItem* leaf = new_item(cell, rule.b, RuleType::LEX, 0);
  ChartItem* item = new_item(cell, rule.a, rule.type, 0);
  item->parses = 1;
  item->children.push_back(BackPointer{rule, leaf, nullptr});
  return item;
}

void Chart::clean_forest(bool test, ContextBuilder& contexts) {
  count_forest(test);
  trim_forest(contexts);
}

void Chart::count_forest(bool test) {
  if (!success()) {
    cells_.clear();
    cells_.shrink_to_fit();
    memory_->release();
    return;
  }
  if (!test) {
    parent_count(*top);
    top->outside_parses = 1;
    outside_parses(*top);
  }
}

void Chart::trim_forest(ContextBuilder& contexts) {
  if (!success()) {
    return;
  }
  trim(*top, contexts);
  for (Cell* cell : cells_) {
    if (cell != nullptr) {
      cell->remove_unused();
    }
  }
}

void Chart::compact() {
  if (!success()) {
    return;
  }
  // What the forest needs, to take the memory in one piece.
  std::unordered_map<const ChartItem*, ChartItem*> moved;
  std::vector<const ChartItem*> order;
  std::size_t bytes = 0;
  {
    std::vector<const ChartItem*> open{top};
    moved.emplace(top, nullptr);
    while (!open.empty()) {
      const ChartItem* item = open.back();
      open.pop_back();
      order.push_back(item);
      bytes += sizeof(ChartItem) + item->children.size() * sizeof(BackPointer);
      for (const BackPointer& bp : item->children) {
        if (moved.emplace(bp.left, nullptr).second) {
          open.push_back(bp.left);
        }
        if (bp.right != nullptr && moved.emplace(bp.right, nullptr).second) {
          open.push_back(bp.right);
        }
      }
    }
  }
  for (const Cell* cell : cells_) {
    if (cell != nullptr) {
      bytes += sizeof(Cell);
      for (const auto& [category, items] : cell->cats()) {
        bytes += 64 + items.size() * sizeof(ChartItem*);  // a node of the map and its items
      }
    }
  }
  auto fresh = std::make_unique<std::pmr::monotonic_buffer_resource>(bytes + bytes / 16 + 1024);
  std::pmr::polymorphic_allocator<> allocator(fresh.get());
  for (const ChartItem* item : order) {
    ChartItem* copy =
        allocator.new_object<ChartItem>(item->category, item->type, item->arity, item->punc, item->x, item->y, fresh.get());
    copy->used = item->used;
    copy->parents = item->parents;
    copy->seen_parents = item->seen_parents;
    copy->parses = item->parses;
    copy->outside_parses = item->outside_parses;
    copy->alpha = item->alpha;
    copy->beta = item->beta;
    copy->computed_probability = item->computed_probability;
    copy->computed_counts = item->computed_counts;
    moved[item] = copy;
  }
  for (const ChartItem* item : order) {
    ChartItem* copy = moved[item];
    copy->children.reserve(item->children.size());
    for (const BackPointer& bp : item->children) {
      BackPointer pointer = bp;
      pointer.left = moved.at(bp.left);
      pointer.right = bp.right == nullptr ? nullptr : moved.at(bp.right);
      copy->children.push_back(pointer);
    }
  }
  for (Cell*& cell : cells_) {
    if (cell == nullptr) {
      continue;
    }
    Cell* copy = allocator.new_object<Cell>(cell->x, cell->y, fresh.get());
    for (const auto& [category, items] : cell->cats()) {
      Cell::Items& target = copy->items_of(category);
      target.reserve(items.size());
      for (const ChartItem* item : items) {
        target.push_back(moved.at(item));
      }
    }
    cell = copy;
  }
  top = moved.at(top);
  memory_ = std::move(fresh);
}

void Chart::parent_count(ChartItem& item) {
  item.used = true;
  for (BackPointer& bp : item.children) {
    bp.left->parents += 1;
    if (!bp.is_unary()) {
      bp.right->parents += 1;
    }
    if (!bp.left->used) {
      parent_count(*bp.left);
    }
    if (!bp.is_unary() && !bp.right->used) {
      parent_count(*bp.right);
    }
  }
}

void Chart::outside_parses(ChartItem& item) {
  item.seen_parents = 0;
  for (BackPointer& bp : item.children) {
    ChartItem& head = *bp.left;
    if (bp.is_unary()) {
      head.outside_parses += item.outside_parses;
      head.seen_parents += 1;
      if (head.seen_parents == head.parents && !head.children.empty()) {
        outside_parses(head);
      }
    } else {
      ChartItem& sister = *bp.right;
      head.seen_parents += 1;
      sister.seen_parents += 1;
      head.outside_parses += item.outside_parses * sister.parses;
      sister.outside_parses += item.outside_parses * head.parses;
      if (head.seen_parents == head.parents && !head.children.empty()) {
        outside_parses(head);
      }
      if (sister.seen_parents == sister.parents && !sister.children.empty()) {
        outside_parses(sister);
      }
    }
  }
  item.used = false;
}

void Chart::trim(ChartItem& item, ContextBuilder& contexts) {
  if (item.used) {
    throw grammar::ParseFailure("Should not be re-entering this chartitem");
  }
  item.used = true;
  for (BackPointer& bp : item.children) {
    grammar_->required_rules.insert(bp.rule);
    if (!bp.left->used) {
      trim(*bp.left, contexts);
    }
    if (bp.is_unary()) {
      contexts.build_unary_context(*this, item, bp);
    } else {
      if (!bp.right->used) {
        trim(*bp.right, contexts);
      }
      contexts.build_binary_context(*this, item, bp);
    }
  }
}

}  // namespace ccgi::parser
