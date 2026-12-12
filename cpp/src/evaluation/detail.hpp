#pragma once

#include <string>
#include <vector>

#include "ccgi/ccg/atoms.hpp"

namespace ccgi::evaluation::detail {

/// SimpleMath.Precision and HarmonicMean, in percent; 0 where a count is 0.
[[nodiscard]] double precision(int correct, int count);
[[nodiscard]] double harmonic_mean(int correct, int gold, int system);

/// The number of an argument after a simplification of the category that
/// may have removed the first one (CCGCategoryUtilities.simplifyCCG and
/// dropArgNoFeats with an argument).
[[nodiscard]] int simplify_ccg_argument(const std::string& category, int argument, ccg::Atoms& atoms);
[[nodiscard]] int drop_arg_no_feats_argument(const std::string& category, int argument, ccg::Atoms& atoms);

/// A key with its value; sorted by value, largest first (ObjectDoublePair).
struct Scored {
  std::string content;
  double value = 0;
};
void sort_scored(std::vector<Scored>& pairs);

}  // namespace ccgi::evaluation::detail
