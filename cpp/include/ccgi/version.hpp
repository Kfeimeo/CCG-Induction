#pragma once

#include <string_view>

namespace ccgi {

/// Version of the C++ port, "MAJOR.MINOR.PATCH".
std::string_view version() noexcept;

}  // namespace ccgi
