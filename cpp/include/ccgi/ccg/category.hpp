#pragma once

// CCG categories as the induction code uses them (CCGInduction.ccg.InducedCAT
// and the category half of CCGCategoryUtilities).
//
// A Category is a value: copying is cheap (result and argument are shared,
// immutable sub-trees) and changing a copy never affects another category,
// which is what the Java code achieves with copy().

#include <compare>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ccgi/ccg/atoms.hpp"

namespace ccgi::ccg {

/// Slash direction; the numbers enter the hash code.
enum class Direction { FW = 1, BW = 2, None = 3 };
[[nodiscard]] std::string_view to_string(Direction direction) noexcept;

/// Thrown where the Java code fails with a runtime exception on a category:
/// reading malformed text, or following a result/argument that is not there.
class CategoryError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Category {
 public:
  /// An atomic category.
  explicit Category(Atom atomic);

  /// this/argument and this\argument.
  [[nodiscard]] Category forward(const Category& argument) const;
  [[nodiscard]] Category backward(const Category& argument) const;
  [[nodiscard]] static Category complex(const Category& result, const Category& argument, Direction direction);

  /// Result and argument; null for an atomic category.
  [[nodiscard]] const Category* res() const noexcept { return res_.get(); }
  [[nodiscard]] const Category* arg() const noexcept { return arg_.get(); }
  /// Like res() and arg(), but throw CategoryError when there is none.
  [[nodiscard]] const Category& result() const;
  [[nodiscard]] const Category& argument() const;

  [[nodiscard]] Direction direction() const noexcept { return direction_; }
  [[nodiscard]] Atom atom() const noexcept { return atom_; }
  [[nodiscard]] int arity() const noexcept { return arity_; }
  [[nodiscard]] bool is_complex() const noexcept { return direction_ != Direction::None; }

  bool modifier = false;      // X|X that modifies X
  int composition_arity = 0;  // arity of the composition that built it
  bool has_conj = false;      // X[conj]
  Atom feature;               // CCGbank feature, e.g. dcl in S[dcl]

  /// True when this category or one inside it carries a feature.
  [[nodiscard]] bool has_feat() const;

  [[nodiscard]] std::string to_string(const Atoms& atoms) const;

  /// InducedCAT.hashCode(); as a 64-bit value it is the category's id in the grammar.
  [[nodiscard]] std::int32_t hash_code() const;
  [[nodiscard]] std::int64_t id() const { return hash_code(); }

  /// InducedCAT.equals: structure, modifier marks, [conj] and features.
  friend bool operator==(const Category& a, const Category& b);
  /// A total order consistent with ==.
  friend std::strong_ordering operator<=>(const Category& a, const Category& b);
  [[nodiscard]] bool equals_without_conj(const Category& other) const;

  /// Number of arguments below the outermost modifier.
  [[nodiscard]] int depth() const;
  [[nodiscard]] int number_of_arguments() const;
  [[nodiscard]] int number_of_nominal_arguments() const;
  /// The n-th argument counted from the innermost one (1-based) and whether
  /// the category taking it is a modifier.
  [[nodiscard]] const Category& argument(int n) const;
  [[nodiscard]] bool argument_is_modifier(int n) const;

  /// A copy without features and modifier marks, at every level.
  [[nodiscard]] Category without_features() const;

 private:
  Category(std::shared_ptr<const Category> result, std::shared_ptr<const Category> argument, Direction direction);

  std::shared_ptr<const Category> res_;
  std::shared_ptr<const Category> arg_;
  Direction direction_ = Direction::None;
  Atom atom_;
  int arity_ = 0;
};

// Tests on the shape of a category. They accept null, like the Java methods.
[[nodiscard]] bool is_n(const Category* c) noexcept;
[[nodiscard]] bool is_np(const Category* c) noexcept;
[[nodiscard]] bool is_s(const Category* c) noexcept;
[[nodiscard]] bool is_conj(const Category* c) noexcept;
/// One of the atoms that count as "atomic" for induction: N, S, NP, PP, conj, QP, M, LCP, LRB.
[[nodiscard]] bool is_atomic(const Category* c) noexcept;
inline bool is_n(const Category& c) noexcept { return is_n(&c); }
inline bool is_np(const Category& c) noexcept { return is_np(&c); }
inline bool is_s(const Category& c) noexcept { return is_s(&c); }
inline bool is_conj(const Category& c) noexcept { return is_conj(&c); }
inline bool is_atomic(const Category& c) noexcept { return is_atomic(&c); }

/// Equality that ignores features and modifier marks and identifies N with NP.
[[nodiscard]] bool soft_equality(const Category* first, const Category* second);
/// Both are N or NP once features are ignored.
[[nodiscard]] bool soft_np_equality(const Category* first, const Category* second);
[[nodiscard]] bool soft_equality_no_conj(const Category& first, const Category& second);

/// Reads a category (InducedCAT.valueOf). Unknown feature names are added to
/// `atoms`. Returns nothing where Java returns null and throws CategoryError
/// where Java fails with an exception.
[[nodiscard]] std::optional<Category> parse_category(std::string_view text, Atoms& atoms);

/// Generalised composition (InducedCAT.GenComp). `forward` selects X/Y Y|Z..
/// over Y|Z.. X\Y; `soft` compares with soft_equality (treebank categories).
[[nodiscard]] std::optional<Category> generalized_composition(const Category& left, const Category& right,
                                                              bool forward, int depth, int max_arity, bool soft);

// Rewrites of CCGbank category strings (CCGCategoryUtilities).
[[nodiscard]] std::string simplify_ccg(std::string_view category);
[[nodiscard]] std::string drop_arg_no_feats(std::string_view category);
[[nodiscard]] std::string no_feats(std::string_view category);
[[nodiscard]] std::string clean_semantics_from_category(std::string_view category);

}  // namespace ccgi::ccg
