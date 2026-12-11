#include "ccgi/ccg/dependencies.hpp"

#include <cstddef>
#include <utility>

namespace ccgi::ccg {

namespace {

template <class T>
T& deref(const std::shared_ptr<T>& p) {
  if (!p) {
    throw CCGcatError("null reference");
  }
  return *p;
}

template <class T>
std::shared_ptr<T> clone(const T& node) {
  return std::make_shared<T>(node);  // shallow: `next` still points into the original list
}

// Java: clone the first node, then replace each `next` by a clone.
template <class T>
std::shared_ptr<T> copy_chain(const T& first) {
  std::shared_ptr<T> result = clone(first);
  const T* from = &first;
  T* to = result.get();
  while (from->next) {
    to->next = clone(*from->next);
    from = from->next.get();
    to = to->next.get();
  }
  return result;
}

}  // namespace

HeadWords HeadWordList::make(std::string word, std::string cat, int index) {
  auto node = std::make_shared<HeadWordList>();
  node->head_word = std::move(word);
  node->lex_cat = std::move(cat);
  node->index = index;
  return node;
}

void HeadWordList::append(const HeadWords& list) {
  const HeadWordList& other = deref(list);
  HeadWords first = clone(other);
  HeadWordList* last = this;
  while (last->next) {
    last = last->next.get();
  }
  last->next = first;
  // `other` may be this very list, which now ends in `first`: read it as it is, like Java.
  const HeadWordList* from = &other;
  HeadWordList* to = first.get();
  while (from->next) {
    to->next = clone(*from->next);
    from = from->next.get();
    to = to->next.get();
  }
}

HeadWords copy(const HeadWords& list) { return copy_chain(deref(list)); }

Deps DepList::make(std::string relation, const HeadWordList* head, const HeadWordList* dependent,
                   int arg_position, int direction, bool modifier) {
  auto node = std::make_shared<DepList>();
  node->rel = std::move(relation);
  node->arg_dir = direction;
  if (head != nullptr) {
    node->head_word = head->head_word;
    node->head_cat = head->lex_cat;
    node->head_index = head->index;
  }
  if (dependent != nullptr) {
    node->arg_word = dependent->head_word;
    node->arg_cat = dependent->lex_cat;
    node->arg_index = dependent->index;
  }
  node->arg_pos = arg_position;
  node->modifier = modifier;
  return node;
}

void DepList::append(Deps list) {
  DepList* last = this;
  while (last->next) {
    last = last->next.get();
  }
  last->next = std::move(list);
}

void DepList::set_to_extracted_bounded() {
  for (DepList* node = this; node != nullptr; node = node->next.get()) {
    node->extracted = true;  // `bounded` stays as it is
  }
}

void DepList::set_to_extracted_unbounded() {
  for (DepList* node = this; node != nullptr; node = node->next.get()) {
    node->extracted = true;
    node->bounded = false;
  }
}

bool DepList::contains_dependency(int index) const {
  for (const DepList* node = this; node != nullptr; node = node->next.get()) {
    if (index == node->arg_index || index == node->head_index) {
      return true;
    }
  }
  return false;
}

Deps copy(const Deps& list) { return copy_chain(deref(list)); }

Deps copy_unfilled(const Deps& list) {
  const DepList& first = deref(list);
  const auto unfilled = [](const DepList& node) { return !node.head_word || !node.arg_word; };
  Deps result;
  if (unfilled(first)) {
    result = clone(first);
  }
  const DepList* from = &first;
  DepList* to = result.get();
  while (from->next) {
    if (unfilled(*from->next)) {
      if (!result) {
        result = clone(*from->next);
        to = result.get();
      } else {
        to->next = clone(*from->next);
        to = to->next.get();
      }
    }
    from = from->next.get();
  }
  return result;
}

void copy_dep_rel(DepRelTable& target, const DepRelTable& source) {
  for (std::size_t i = 0; i < source.size(); ++i) {
    for (std::size_t j = 0; j < source.size(); ++j) {
      if (source.at(i).at(j)) {
        target.at(i).at(j) = source[i][j];
      }
    }
  }
}

void add_dependency(DepRelTable& target, const DepList& filled) {
  if (filled.arg_index < 0 || filled.head_index < 0) {
    throw CCGcatError("dependency without word positions");
  }
  target.at(static_cast<std::size_t>(filled.arg_index)).at(static_cast<std::size_t>(filled.head_index)) =
      DepRel{filled.head_cat, filled.arg_pos, filled.extracted, filled.bounded, filled.modifier};
}

}  // namespace ccgi::ccg
