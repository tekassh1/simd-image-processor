#include "naive/processor.h"

#include "common/image.h"
#include "common/g_kernel.h"
#include "common/thread_pool.h"
#include "common/timer.h"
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

    TIME_BLOCK("Horizontal pass",
        // Horizontal pass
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
    );

    TIME_BLOCK("Vertical pass",
        // Vertical pass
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
    );
}

void gaussianBlurNaiveMt(
    Image& image,
    const std::vector<float>& kernel,
    ThreadPool& thread_pool
) {
    const std::size_t width = static_cast<std::size_t>(image.width);
    const std::size_t height = static_cast<std::size_t>(image.height);
    const std::size_t channels = static_cast<std::size_t>(image.channels);

    if (width == 0 || height == 0) {
        return;
    }

    std::vector<float> temp(image.pixels.size());

    const std::size_t taskCount = std::min(height, thread_pool.size());
    const std::size_t base = height / taskCount;
    const std::size_t remainder = height % taskCount;

    TIME_BLOCK("Horizontal pass MT", 
        // Horizontal pass
        for (std::size_t i = 0; i < taskCount; ++i) {
            const std::size_t begin = i * base + std::min(i, remainder);
            const std::size_t end = begin + base + (i < remainder ? 1 : 0);

            thread_pool.enqueue([&, begin, end]() {
                for (std::size_t y = begin; y < end; ++y) {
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
                                    static_cast<std::size_t>(neighborX), y, c
                                ) * kernel[static_cast<std::size_t>(k + KERNEL_RADIUS)];
                            }

                            const std::size_t index =
                                (y * width + x) * channels + c;

                            temp[index] = sum;
                        }
                    }
                }
            });
        }

        thread_pool.wait();
    );

    TIME_BLOCK("Vertical pass MT", 
        // Vertical pass
        for (std::size_t i = 0; i < taskCount; ++i) {
            const std::size_t begin = i * base + std::min(i, remainder);
            const std::size_t end = begin + base + (i < remainder ? 1 : 0);

            thread_pool.enqueue([&, begin, end]() {
                for (std::size_t y = begin; y < end; ++y) {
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
            });
        }

        thread_pool.wait();
    );
}

void invertNaive(Image& image)
{
    const std::size_t totalSize = image.pixels.size();

    for (std::size_t i = 0; i < totalSize; ++i) {
        image.pixels[i] = 255 - image.pixels[i];
    }
}

void invertNaiveMt(Image& image, ThreadPool& thread_pool)
{
    const std::size_t totalSize = image.pixels.size();

    if (totalSize == 0) {
        return;
    }

    const std::size_t taskCount = std::min(totalSize, thread_pool.size());
    const std::size_t base = totalSize / taskCount;
    const std::size_t remainder = totalSize % taskCount;

    for (std::size_t i = 0; i < taskCount; ++i) {
        const std::size_t begin = i * base + std::min(i, remainder);
        const std::size_t end = begin + base + (i < remainder ? 1 : 0);

        thread_pool.enqueue([&, begin, end]() {
            for (std::size_t j = begin; j < end; ++j) {
                image.pixels[j] = 255 - image.pixels[j];
            }
        });
    }

    thread_pool.wait();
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

Image resizeNaiveMt(const Image& source, ThreadPool& thread_pool)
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

    const std::size_t height = RESULT_HEIGHT;
    const std::size_t taskCount = std::min(height, thread_pool.size());

    const std::size_t base = height / taskCount;
    const std::size_t remainder = height % taskCount;

    for (std::size_t i = 0; i < taskCount; ++i) {
        const std::size_t begin = i * base + std::min(i, remainder);
        const std::size_t end = begin + base + (i < remainder ? 1 : 0);

        thread_pool.enqueue([&, begin, end]() {
            for (std::size_t y = begin; y < end; ++y) {
                for (int x = 0; x < RESULT_WIDTH; ++x) {
                    const int srcX = x * source.width / RESULT_WIDTH;
                    const int srcY =
                        static_cast<int>(y) * source.height / RESULT_HEIGHT;

                    for (int c = 0; c < result.channels; ++c) {
                        result.at(x, static_cast<int>(y), c) =
                            source.at(srcX, srcY, c);
                    }
                }
            }
        });
    }

    thread_pool.wait();

    return result;
}

void processImageNaiveMt(ThreadPool& thread_pool, const std::string& path) {
    TIME_BLOCK("Total MT",
        Image image;

        TIME_BLOCK("Load image MT",
            image = loadImage(path)
        );

        Image resultImage;

        TIME_BLOCK("Resize image MT",
            resultImage = resizeNaiveMt(image, thread_pool)
        );

        TIME_BLOCK("Gaussian blur image MT",
            gaussianBlurNaiveMt(
                resultImage,
                generateGKernel(),
                thread_pool
            )
        );

        TIME_BLOCK("Invert image MT",
            invertNaiveMt(resultImage, thread_pool)
        );

        TIME_BLOCK("Save image MT",
            saveImage(
                resultImage,
                "out-" + std::filesystem::path(path).filename().string()
            )
        );
    );
}

void processImageNaive(const std::string& path) {
    TIME_BLOCK("Total",
        Image image;

        TIME_BLOCK("Load image",
            image = loadImage(path)
        );

        Image resultImage;

        TIME_BLOCK("Resize image",
            resultImage = resizeNaive(image)
        );

        TIME_BLOCK("Gaussian blur image",
            gaussianBlurNaive(resultImage, generateGKernel())
        );

        TIME_BLOCK("Invert image",
            invertNaive(resultImage)
        );

        TIME_BLOCK("Save image",
            saveImage(
                resultImage,
                "out-" + std::filesystem::path(path).filename().string()
            )
        );  
    );
}
