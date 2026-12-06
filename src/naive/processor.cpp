#include "naive/processor.h"

#include "common/image.h"
#include "common/g_kernel.h"
#include "loader/image_loader.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <iostream>
#include <filesystem>

void gaussianBlurNaive(Image& image, const std::vector<float>& kernel)
{
    const std::size_t width = static_cast<std::size_t>(image.width);
    const std::size_t height = static_cast<std::size_t>(image.height);
    const std::size_t channels = static_cast<std::size_t>(image.channels);

    std::vector<float> temp(image.pixels.size());

    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t c = 0; c < channels; ++c) {

                float sum = 0.0f;

                for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; ++k) {
                    const int neighborX = std::clamp(
                        static_cast<int>(x) + k,
                        0,
                        static_cast<int>(width) - 1
                    );

                    sum += image.at(
                        static_cast<std::size_t>(neighborX),
                        y,
                        c
                    ) * kernel[static_cast<std::size_t>(k + KERNEL_RADIUS)];
                }

                const std::size_t index =
                    (y * width + x) * channels + c;

                temp[index] = sum;
            }
        }
    }

    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t c = 0; c < channels; ++c) {

                float sum = 0.0f;

                for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; ++k) {
                    const int neighborY = std::clamp(
                        static_cast<int>(y) + k,
                        0,
                        static_cast<int>(height) - 1
                    );

                    const std::size_t index =
                        (static_cast<std::size_t>(neighborY) * width + x)
                        * channels + c;

                    sum += temp[index] *
                        kernel[static_cast<std::size_t>(k + KERNEL_RADIUS)];
                }

                image.at(x, y, c) = static_cast<unsigned char>(
                    std::clamp(std::lround(sum), 0L, 255L)
                );
            }
        }
    }
}

void invertNaive(Image& image)
{
    const std::size_t totalSize = image.pixels.size();

    for (std::size_t i = 0; i < totalSize; ++i) {
        image.pixels[i] = 255 - image.pixels[i];
    }
}


Image resizeNaive(const Image& source)
{
    constexpr int RESULT_WIDTH = 1024;
    constexpr int RESULT_HEIGHT = 1024;

    Image result;

    result.width = RESULT_WIDTH;
    result.height = RESULT_HEIGHT;
    result.channels = source.channels;

    result.pixels.resize(
        static_cast<std::size_t>(RESULT_WIDTH) *
        RESULT_HEIGHT *
        result.channels
    );

    for (int y = 0; y < RESULT_HEIGHT; ++y) {
        for (int x = 0; x < RESULT_WIDTH; ++x) {

            const int srcX =
                x * source.width / RESULT_WIDTH;

            const int srcY =
                y * source.height / RESULT_HEIGHT;
    
            for (int c = 0; c < result.channels; ++c) {
                result.at(x, y, c) =
                    source.at(srcX, srcY, c);
            }
        }
    }

    return result;
}

void processImageNaive(const std::string& path) {
    // auto start = std::chrono::steady_clock::now();

    Image image = loadImage(path);

    // auto end = std::chrono::steady_clock::now();
    // std::chrono::duration<double> elapsed = end - start;
    // std::cout << "Load image: " << elapsed.count() << " s." << std::endl;

    // start = std::chrono::steady_clock::now();

    Image resultImage = resizeNaive(image);

    // end = std::chrono::steady_clock::now();
    // elapsed = end - start;
    // std::cout << "Resize image: " << elapsed.count() << " s." << std::endl;

    // start = std::chrono::steady_clock::now();

	gaussianBlurNaive(resultImage, generateGKernel());

    // end = std::chrono::steady_clock::now();
    // elapsed = end - start;
    // std::cout << "Gaussian blur image: " << elapsed.count() << " s." << std::endl;

    // start = std::chrono::steady_clock::now();

    invertNaive(resultImage);

    // end = std::chrono::steady_clock::now();
    // elapsed = end - start;
    // std::cout << "Invert image: " << elapsed.count() << " s." << std::endl;

    // start = std::chrono::steady_clock::now();

    saveImage(resultImage, "out-" + std::filesystem::path(path).filename().string());

    // end = std::chrono::steady_clock::now();
    // elapsed = end - start;
    // std::cout << "Save image: " << elapsed.count() << " s." << std::endl;
}
