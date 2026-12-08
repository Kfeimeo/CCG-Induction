// Head words and word-word dependencies of the feature structures in
// ccgcat.hpp. Port of ccg.HeadWordList, ccg.DepList and ccg.DepRel.
//
// Both lists are singly linked and their nodes are shared and modified in
// place, exactly as in the Java code: which categories see an appended head
// word depends on that sharing, so it is part of the behaviour.
#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ccgi::ccg {

// Raised where the Java code would fail with a runtime exception, such as
// following a reference that is null.
class CCGcatError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct HeadWordList;
using HeadWords = std::shared_ptr<HeadWordList>;

struct HeadWordList {
  std::optional<std::string> head_word;
  std::optional<std::string> lex_cat;
  int index = -1;
  HeadWords next;

  [[nodiscard]] static HeadWords make(std::string word, std::string cat, int index);
  // Appends a copy of `list` to the end of this list.
  void append(const HeadWords& list);
};

// A copy of every node of the list.
[[nodiscard]] HeadWords copy(const HeadWords& list);

struct DepList;
using Deps = std::shared_ptr<DepList>;

struct DepList {
  std::string rel;  // always "arg"
  std::optional<std::string> head_word;
  std::optional<std::string> head_cat;
  int head_index = -1;
  std::optional<std::string> arg_word;
  std::optional<std::string> arg_cat;
  int arg_pos = 0;  // the argument slot of the head's category
  int arg_index = -1;
  bool extracted = false;  // a long-range dependency
  bool bounded = true;
  bool modifier = false;
  Deps next;
  int arg_dir = -1;  // CCGcat::FW or CCGcat::BW

  // Only the first word of `head` and `dependent` is used; either may be null.
  [[nodiscard]] static Deps make(std::string relation, const HeadWordList* head, const HeadWordList* dependent,
                                 int arg_position, int direction, bool modifier);
  // Links `list` itself (not a copy) to the end of this list.
  void append(Deps list);
  void set_to_extracted_bounded();
  void set_to_extracted_unbounded();
  [[nodiscard]] bool is_local() const noexcept { return !extracted; }
  [[nodiscard]] bool contains_dependency(int index) const;
};

[[nodiscard]] Deps copy(const Deps& list);
// The dependencies that still lack their head or argument word. As in Java,
// the last node of the result keeps the rest of the original list.
[[nodiscard]] Deps copy_unfilled(const Deps& list);

// One cell of the dependency matrix of a sentence: [argument][head].
struct DepRel {
  std::optional<std::string> cat;  // the lexical category of the head
  int slot = 0;
  bool extracted = false;
  bool bounded = true;
  bool modifier = false;
};
using DepRelTable = std::vector<std::vector<std::optional<DepRel>>>;

void copy_dep_rel(DepRelTable& target, const DepRelTable& source);
// Enters the first dependency of `filled`.
void add_dependency(DepRelTable& target, const DepList& filled);

}  // namespace ccgi::ccg
