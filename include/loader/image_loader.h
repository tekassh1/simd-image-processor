#pragma once

#include "common/image.h"

#include <string>

Image loadImage(const std::string& path);

void saveImage(const Image& image, const std::string& path);
