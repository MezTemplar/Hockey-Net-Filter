#pragma once

#include <cstdint>
#include <string>
#include <vector>

std::vector<uint8_t> renderCaption(const std::string& text, int fontPx, int& w, int& h);
