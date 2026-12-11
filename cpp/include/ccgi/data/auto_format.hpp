#pragma once

// Derivations in the AUTO format of CCGbank and of the C&C parser
// (CCGCategoryUtilities.AUTOto*, Sentence(String AUTO, Grammar)):
//
//   (<T S 1 2> (<L N PRP PRP I N>) (<T S\N 0 1> ... ))
//
// A leaf is (<L category tag tag word annotation>); C&C swaps word and tag.

#include <string>
#include <string_view>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/data/sentence.hpp"

namespace ccgi::data {

/// The lexical categories, tags and words of a derivation, left to right.
/// Application-only slashes ("\." and "/.") are read as plain ones.
[[nodiscard]] std::vector<std::string> auto_to_cats(std::string_view derivation);
[[nodiscard]] std::vector<std::string> auto_to_tags(std::string_view derivation, config::AutoType type);
[[nodiscard]] std::vector<std::string> auto_to_words(std::string_view derivation, config::AutoType type);

/// The sentence of a derivation. Unless training is supervised, every token
/// is restricted to the category it has in the derivation.
[[nodiscard]] Sentence sentence_from_auto(std::string_view derivation, const ReadContext& context);

}  // namespace ccgi::data
