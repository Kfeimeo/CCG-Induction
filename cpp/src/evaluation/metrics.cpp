#include "detail.hpp"

#include <algorithm>

namespace ccgi::evaluation::detail {

double precision(int correct, int count) {
  return correct == 0 || count == 0 ? 0.0 : 100.0 * correct / count;
}

double harmonic_mean(int correct, int gold, int system) {
  if (correct == 0 || gold == 0 || system == 0) {
    return 0.0;
  }
  const double p = 1.0 * correct / system;
  const double r = 1.0 * correct / gold;
  return 100 * 2 * p * r / (p + r);
}

void sort_scored(std::vector<Scored>& pairs) {
  std::stable_sort(pairs.begin(), pairs.end(), [](const Scored& one, const Scored& two) { return one.value > two.value; });
}

}
