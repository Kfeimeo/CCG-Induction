#pragma once

// Atomic categories (CCGInduction.ccg.CCGAtomic and the atom-related static
// state of InducedCAT). The Java code keeps one global list of names; here it
// is an object owned by the grammar.

#include <compare>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ccgi::ccg {

/// An interned atom name: S, N, a punctuation mark, a CCGbank feature, ...
class Atom {
 public:
  constexpr Atom() = default;
  constexpr explicit Atom(int id) : id_(id) {}
  [[nodiscard]] constexpr int id() const noexcept { return id_; }
  [[nodiscard]] constexpr bool valid() const noexcept { return id_ >= 0; }
  friend constexpr auto operator<=>(Atom, Atom) = default;

 private:
  int id_ = -1;  // -1: no atom (Java null)
};

// The atoms every table starts with, in the order the Java classes create
// them. Ids enter the category hash codes, so the order matters.
namespace atom {
inline constexpr Atom N{0};
inline constexpr Atom S{1};
inline constexpr Atom PP{2};
inline constexpr Atom NP{3};
inline constexpr Atom COLON{4};
inline constexpr Atom SEMICOLON{5};
inline constexpr Atom COMMA{6};
inline constexpr Atom PERIOD{7};
inline constexpr Atom RRB{8};
inline constexpr Atom LRB{9};
inline constexpr Atom LCP{10};  // Chinese: localiser phrase
inline constexpr Atom M{11};    // Chinese: measure word
inline constexpr Atom QP{12};   // Chinese: quantifier phrase
inline constexpr Atom LQU{13};
inline constexpr Atom RQU{14};
inline constexpr Atom TOP{15};
inline constexpr Atom conj{16};
}  // namespace atom

/// The table of atom names plus the set of atoms that act as punctuation.
/// Safe for concurrent use.
class Atoms {
 public:
  Atoms();
  Atoms(const Atoms& other);
  Atoms& operator=(const Atoms& other);

  /// The atom of that name, created if needed (new CCGAtomic(name)).
  Atom intern(std::string_view name);
  /// The atom of that name if it exists (CCGAtomic.valueOf).
  [[nodiscard]] std::optional<Atom> find(std::string_view name) const;
  [[nodiscard]] std::string name(Atom atom) const;
  [[nodiscard]] std::size_t size() const;

  /// Atoms that are punctuation categories (InducedCAT.punc).
  void add_punctuation(Atom atom);
  [[nodiscard]] bool is_punctuation(Atom atom) const;
  [[nodiscard]] std::vector<Atom> punctuation() const;

 private:
  mutable std::shared_mutex mutex_;
  std::vector<std::string> names_;
  std::unordered_map<std::string, int> ids_;
  std::vector<Atom> punctuation_;
};

/// Atoms the root may rewrite to (InducedCAT.TOP(atom)).
[[nodiscard]] constexpr bool top_can_generate(Atom a) noexcept { return a == atom::N || a == atom::S; }

}  // namespace ccgi::ccg
