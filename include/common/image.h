#pragma once 

#include "common/constants.h"

#include <vector>
#include <cstdint>

struct Image
{
    int width = 0;
    int height = 0;
    int channels = IMAGE_CHANNELS;

    std::vector<unsigned char> pixels;

	__attribute__((always_inline)) inline unsigned char& at(const std::size_t x, const std::size_t y, const std::size_t channel) {
		return pixels[(y * width + x) * channels + channel];
	}

    __attribute__((always_inline)) inline const unsigned char& at(const std::size_t x, const std::size_t y, const std::size_t channel) const {
		return pixels[(y * width + x) * channels + channel];
	}
};
