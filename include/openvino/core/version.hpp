// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <map>
#include <ostream>
#include <string>

#include "openvino/core/core_visibility.hpp"

#define OPENVINO_VERSION_MAJOR 2027
#define OPENVINO_VERSION_MINOR 0
#define OPENVINO_VERSION_PATCH 0
#define CI_BUILD_NUMBER "2027.0.0"

namespace ov {

#pragma pack(push, 1)
struct Version {
    const char* buildNumber;
    const char* description;
};
#pragma pack(pop)

OPENVINO_API
std::ostream& operator<<(std::ostream& s, const Version& version);

OPENVINO_API
std::ostream& operator<<(std::ostream& s, const std::map<std::string, Version>& versions);

OPENVINO_API_C(const Version) get_openvino_version() noexcept;

}  // namespace ov
