// Feature structures over CCG categories: every (sub)category carries the
// head words it stands for and the dependencies its arguments will fill.
// Combining two of them with a combinatory rule yields the word-word
// dependencies of a derivation. Port of ccg.CCGcat (Julia Hockenmaier's
// StatCCG code).
//
// This is a deliberately literal port. The Java code works on a graph of
// mutable objects: operations copy some parts, share others, and modify
// their arguments (unification marks dependencies of the argument category
// as extracted, type raising embeds the raised category in the result).
// Results depend on these details, so categories are handled through shared
// pointers and behave like the Java objects. Consequently the operations are
// not safe to run concurrently on categories that share structure.
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "ccgi/ccg/dependencies.hpp"
#include "ccgi/config/configuration.hpp"

namespace ccgi::ccg {

enum class DepType { CCG, CoNLL };

class CCGcat;
using CatPtr = std::shared_ptr<CCGcat>;

class CCGcat {
 public:
  static constexpr int FW = 0;
  static constexpr int BW = 1;
  static constexpr int NODIR = -1;

  // Identity of this (sub)category; unification gives matched parts one id.
  int id = 0;
  // Parts with the same head id share their head word.
  int head_id = 0;
  std::string cat_string;
  CatPtr argument;
  CatPtr result;
  std::weak_ptr<CCGcat> function;  // the category this one is the result or argument of
  int arg_dir = NODIR;
  Deps dependencies;         // to be filled by whatever instantiates this category
  Deps filled_dependencies;  // established by the last rule application
  HeadWords heads;
  HeadWords conj_heads;
  bool extracted = false;
  bool bounded = true;

  // The category of a word; `index` is the word's position in the sentence.
  [[nodiscard]] static CatPtr lex_cat(std::string word, const std::string& cat, int index);

  // X/Y Y -> X and Y X\Y -> X. Null if the categories do not fit.
  [[nodiscard]] static CatPtr apply(const CatPtr& functor, const CatPtr& arg);
  // X|Y Y|Z.. -> X|Z.. Null if the categories do not fit.
  [[nodiscard]] static CatPtr compose(const CatPtr& functor, const CatPtr& arg);
  // X X[conj] -> X
  [[nodiscard]] static CatPtr coordinate(const CatPtr& cat1, const CatPtr& cat2, DepType dep_type,
                                         config::CoNLLDependency style);
  // conj X -> X[conj]
  [[nodiscard]] static CatPtr conjunction(const CatPtr& cat, const CatPtr& conj_cat, DepType dep_type,
                                          config::CoNLLDependency style);
  // (X\Y)/Z Y/Z -> X/Z
  [[nodiscard]] static CatPtr substitute(const CatPtr& cat1, const CatPtr& cat2, DepType dep_type,
                                         config::CoNLLDependency style);
  [[nodiscard]] static CatPtr punctuation(const CatPtr& cat, const CatPtr& punctuation_cat);
  // A unary rule that rewrites the daughter to `cat`.
  [[nodiscard]] static CatPtr type_changing_rule(const CatPtr& daughter, const std::string& cat);
  // X -> T|(T|X) as spelled by `type_raised`; null if that is not a type-raised category.
  [[nodiscard]] static CatPtr type_raise_to(const CatPtr& x, const std::string& type_raised);
  // X -> T/(T\X) (direction FW) or T\(T/X) (direction BW). `x` becomes part of the result.
  [[nodiscard]] static CatPtr type_raise(const CatPtr& x, const std::string& t, int direction);

  void set_heads(const HeadWords& head_words);
  void set_conj_heads(const HeadWords& head_words);

  // The category with the head ids of those parts whose head differs from the head of the whole.
  [[nodiscard]] std::string cat_string_indexed() const;
  [[nodiscard]] CatPtr copy() const;
  [[nodiscard]] bool is_atomic() const noexcept { return !result || !argument; }
};

}  // namespace ccgi::ccg
