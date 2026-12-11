#include "ccgi/ccg/atoms.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>

namespace ccgi::ccg {

Atoms::Atoms() {
  for (const char* name : {"N", "S", "PP", "NP", ":", ";", ",", ".", "RRB", "LRB", "LCP", "M", "QP", "LQU", "RQU",
                           "TOP", "conj"}) {
    intern(name);
  }
}

Atoms::Atoms(const Atoms& other) {
  std::shared_lock lock(other.mutex_);
  names_ = other.names_;
  ids_ = other.ids_;
  punctuation_ = other.punctuation_;
}

Atoms& Atoms::operator=(const Atoms& other) {
  if (this != &other) {
    Atoms copy(other);
    std::unique_lock lock(mutex_);
    names_ = std::move(copy.names_);
    ids_ = std::move(copy.ids_);
    punctuation_ = std::move(copy.punctuation_);
  }
  return *this;
}

Atom Atoms::intern(std::string_view name) {
  {
    std::shared_lock lock(mutex_);
    if (const auto it = ids_.find(std::string(name)); it != ids_.end()) {
      return Atom(it->second);
    }
  }
  std::unique_lock lock(mutex_);
  const auto [it, inserted] = ids_.try_emplace(std::string(name), static_cast<int>(names_.size()));
  if (inserted) {
    names_.emplace_back(name);
  }
  return Atom(it->second);
}

std::optional<Atom> Atoms::find(std::string_view name) const {
  std::shared_lock lock(mutex_);
  if (const auto it = ids_.find(std::string(name)); it != ids_.end()) {
    return Atom(it->second);
  }
  return std::nullopt;
}

std::string Atoms::name(Atom atom) const {
  std::shared_lock lock(mutex_);
  if (!atom.valid() || static_cast<std::size_t>(atom.id()) >= names_.size()) {
    throw std::out_of_range("unknown atom id " + std::to_string(atom.id()));
  }
  return names_[static_cast<std::size_t>(atom.id())];
}

std::size_t Atoms::size() const {
  std::shared_lock lock(mutex_);
  return names_.size();
}

void Atoms::add_punctuation(Atom atom) {
  std::unique_lock lock(mutex_);
  if (std::find(punctuation_.begin(), punctuation_.end(), atom) == punctuation_.end()) {
    punctuation_.push_back(atom);
  }
}

bool Atoms::is_punctuation(Atom atom) const {
  std::shared_lock lock(mutex_);
  return atom.valid() && std::find(punctuation_.begin(), punctuation_.end(), atom) != punctuation_.end();
}

std::vector<Atom> Atoms::punctuation() const {
  std::shared_lock lock(mutex_);
  return punctuation_;
}

}  // namespace ccgi::ccg
