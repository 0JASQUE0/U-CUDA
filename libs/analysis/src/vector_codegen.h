#pragma once
#include "ucuda/domain/adaptive_settings.h"
#include "ucuda/domain/system.h"
#include "ucuda/domain/system_record.h"
#include <map>
#include <string>
#include <vector>

namespace ucuda::full_precision {
using VectorFields = std::map<std::string, std::string>;

void add_vector_scheme(VectorFields& fields, const System& sys, const std::vector<CustomScheme>& custom,
                       const std::string& scheme, const AdaptiveSettings& adaptive, bool reference = false);
}
