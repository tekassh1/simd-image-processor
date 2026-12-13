#pragma once

#include "common/image.h"
#include "common/thread_pool.h"

#include <string>

void gaussianBlurAVX2(
    Image& image, 
    const std::vector<float>& kernel
);

void invertAVX2(Image& image);

Image resizeAVX2(const Image& source);

void processImageAVX2(const std::string& path);
void processImageAVX2Mt(ThreadPool& thread_pool, const std::string& path);
