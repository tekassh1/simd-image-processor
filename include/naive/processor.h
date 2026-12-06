#pragma once

#include "common/image.h"

#include <string>

void gaussianBlurNaive(Image& image, const std::vector<float>& kernel);

void invertNaive(Image& image);

Image resizeNaive(const Image& source);

void processImageNaive(const std::string& path);
