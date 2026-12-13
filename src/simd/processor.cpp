#include "simd/processor.h"

#include "common/image.h"
#include "common/g_kernel.h"
#include "common/thread_pool.h"
#include "common/timer.h"
#include "loader/image_loader.h"

#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <iostream>
#include <filesystem>

namespace {

template <typename Fn>
void parallelRanges(ThreadPool& thread_pool, std::size_t total, Fn&& fn)
{
    if (total == 0) {
        return;
    }

    const std::size_t taskCount = std::min(total, thread_pool.size());
    const std::size_t base = total / taskCount;
    const std::size_t remainder = total % taskCount;

    for (std::size_t i = 0; i < taskCount; ++i) {
        const std::size_t begin = i * base + std::min(i, remainder);
        const std::size_t end = begin + base + (i < remainder ? 1 : 0);

        thread_pool.enqueue([&fn, begin, end]() {
            fn(begin, end);
        });
    }

    thread_pool.wait();
}

} // namespace


void horizontalAVX2(
    const Image& image,
    std::vector<float>& temp,
    const std::vector<float>& kernel,
    int yBegin,
    int yEnd
) {
    const int width = image.width;

    const int rowSize = width * image.channels;

    const __m256 zero = _mm256_setzero_ps();

    auto processScalar = [&](int y, int j) {
        const int x = j / image.channels;
        const int c = j % image.channels;

        float sum = 0.0f;

        for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; ++k) {
            const int neighborX = std::clamp(
                x + k,
                0,
                width - 1
            );

            const std::size_t index =
                (static_cast<std::size_t>(y) * width + neighborX)
                * image.channels + c;

            sum += image.pixels[index] *
                   kernel[k + KERNEL_RADIUS];
        }

        const std::size_t outputIndex =
            static_cast<std::size_t>(y) * rowSize + j;

        temp[outputIndex] = sum;
    };

    for (int y = yBegin; y < yEnd; ++y) {
        const unsigned char* srcRow =
            image.pixels.data() + static_cast<std::size_t>(y) * rowSize;

        float* dstRow =
            temp.data() + static_cast<std::size_t>(y) * rowSize;

        int j = 0;

        if (width > 2 * KERNEL_RADIUS) {
            const int leftEnd = KERNEL_RADIUS * image.channels;
            const int rightEnd = (width - KERNEL_RADIUS) * image.channels;

            for (; j < leftEnd; ++j) {
                processScalar(y, j);
            }

            for (; j + 8 <= rightEnd; j += 8) {
                __m256 sum = zero;

                for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; ++k) {

                    const int offset = k * image.channels;

                    __m128i bytes = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i*>(
                            srcRow + j + offset
                        )
                    );

                    __m256i ints = _mm256_cvtepu8_epi32(bytes);
                    __m256 values = _mm256_cvtepi32_ps(ints);
                    __m256 weight = _mm256_set1_ps(
                        kernel[k + KERNEL_RADIUS]
                    );

                    __m256 product = _mm256_mul_ps(values, weight);
                    sum = _mm256_add_ps(sum, product);
                }

                _mm256_storeu_ps(dstRow + j, sum);
            }
        }

        for (; j < rowSize; ++j) {
            processScalar(y, j);
        }
    }
}

void verticalAVX2(
    Image& image,
    const std::vector<float>& temp,
    const std::vector<float>& kernel,
    int yBegin,
    int yEnd
) {
    const int width = image.width;
    const int height = image.height;

    const int rowSize = width * image.channels;

    const __m256 zero = _mm256_setzero_ps();
    const __m256 maxValue = _mm256_set1_ps(255.0f);
    const __m256 half = _mm256_set1_ps(0.5f);

    for (int y = yBegin; y < yEnd; ++y) {
        int j = 0;

        for (; j + 8 <= rowSize; j += 8) {
            __m256 sum = zero;

            for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; ++k) {

                const int neighborY = std::clamp(
                    y + k,
                    0,
                    height - 1
                );

                const std::size_t index =
                    static_cast<std::size_t>(neighborY) * rowSize + j;

                __m256 values = _mm256_loadu_ps(
                    temp.data() + index
                );

                __m256 weight = _mm256_set1_ps(
                    kernel[k + KERNEL_RADIUS]
                );

                __m256 product = _mm256_mul_ps(values, weight);
                sum = _mm256_add_ps(sum, product);
            }

            sum = _mm256_max_ps(sum, zero);
            sum = _mm256_min_ps(sum, maxValue);
            sum = _mm256_add_ps(sum, half);

            __m256i ints = _mm256_cvttps_epi32(sum);

            __m128i low = _mm256_castsi256_si128(ints);
            __m128i high = _mm256_extracti128_si256(ints, 1);

            __m128i packed16 = _mm_packus_epi32(low, high);

            __m128i packed8 = _mm_packus_epi16(
                packed16,
                _mm_setzero_si128()
            );

            const std::size_t outputIndex =
                static_cast<std::size_t>(y) * rowSize + j;

            _mm_storel_epi64(
                reinterpret_cast<__m128i*>(
                    image.pixels.data() + outputIndex
                ),
                packed8
            );
        }

        for (; j < rowSize; ++j) {
            float sum = 0.0f;

            for (int k = -KERNEL_RADIUS;
                 k <= KERNEL_RADIUS;
                 ++k) {

                const int neighborY = std::clamp(
                    y + k,
                    0,
                    height - 1
                );

                const std::size_t index =
                    static_cast<std::size_t>(neighborY) * rowSize + j;

                sum += temp[index] *
                       kernel[k + KERNEL_RADIUS];
            }

            image.pixels[
                static_cast<std::size_t>(y) * rowSize + j
            ] = static_cast<unsigned char>(
                std::clamp(std::lround(sum), 0L, 255L)
            );
        }
    }
}

void gaussianBlurAVX2(
    Image& image,
    const std::vector<float>& kernel
) {
    const std::size_t totalSize = image.pixels.size();
    const int height = image.height;

    std::vector<float> temp(totalSize);

    TIME_BLOCK("Horizontal pass SIMD",
        horizontalAVX2(image, temp, kernel, 0, height)
    );

    TIME_BLOCK("Vertical pass SIMD",
        verticalAVX2(image, temp, kernel, 0, height)
    );
}

void gaussianBlurAVX2Mt(
    Image& image,
    const std::vector<float>& kernel,
    ThreadPool& thread_pool
) {
    if (image.width == 0 || image.height == 0) {
        return;
    }

    std::vector<float> temp(image.pixels.size());

    TIME_BLOCK("Horizontal pass SIMD MT",
        parallelRanges(
            thread_pool,
            static_cast<std::size_t>(image.height),
            [&](std::size_t begin, std::size_t end) {
                horizontalAVX2(
                    image, temp, kernel,
                    static_cast<int>(begin), static_cast<int>(end)
                );
            }
        )
    );

    TIME_BLOCK("Vertical pass SIMD MT",
        parallelRanges(
            thread_pool,
            static_cast<std::size_t>(image.height),
            [&](std::size_t begin, std::size_t end) {
                verticalAVX2(
                    image, temp, kernel,
                    static_cast<int>(begin), static_cast<int>(end)
                );
            }
        )
    );
}

static void invertAVX2Range(
    unsigned char* data,
    std::size_t begin,
    std::size_t end
) {
    const __m256i maxValue = _mm256_set1_epi8(-1);

    std::size_t i = begin;

    for (; i + 128 <= end; i += 128) {

        __m256i pixels0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(data + i)
        );
        __m256i pixels1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(data + i + 32)
        );
        __m256i pixels2 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(data + i + 64)
        );
        __m256i pixels3 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(data + i + 96)
        );

        pixels0 = _mm256_sub_epi8(maxValue, pixels0);
        pixels1 = _mm256_sub_epi8(maxValue, pixels1);
        pixels2 = _mm256_sub_epi8(maxValue, pixels2);
        pixels3 = _mm256_sub_epi8(maxValue, pixels3);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), pixels0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i + 32), pixels1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i + 64), pixels2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i + 96), pixels3);
    }

    for (; i + 32 <= end; i += 32) {
        __m256i pixels = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(data + i)
        );

        pixels = _mm256_sub_epi8(maxValue, pixels);

        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(data + i),
            pixels
        );
    }

    for (; i < end; ++i) {
        data[i] = 255 - data[i];
    }
}

void invertAVX2(Image& image)
{
    invertAVX2Range(image.pixels.data(), 0, image.pixels.size());
}

void invertAVX2Mt(Image& image, ThreadPool& thread_pool)
{
    unsigned char* data = image.pixels.data();

    parallelRanges(
        thread_pool,
        image.pixels.size(),
        [data](std::size_t begin, std::size_t end) {
            invertAVX2Range(data, begin, end);
        }
    );
}

static void resizeAVX2Rows(
    const Image& source,
    Image& result,
    int yBegin,
    int yEnd
) {
    constexpr int RESULT_WIDTH = 1024;
    constexpr int RESULT_HEIGHT = 1024;
    constexpr int CHANNELS = 3;

    const std::size_t sourceRowBytes =
        static_cast<std::size_t>(source.width) * CHANNELS;

    std::vector<uint32_t> rowBuffer(
        (sourceRowBytes + 4) / 4
    );

    const __m256i sourceWidth =
        _mm256_set1_epi32(source.width);

    const __m256i three =
        _mm256_set1_epi32(3);

    const __m256i shuffleMask = _mm256_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9,
        10, 12, 13, 14, -1, -1, -1, -1,

        0, 1, 2, 4, 5, 6, 8, 9,
        10, 12, 13, 14, -1, -1, -1, -1
    );

    int cachedSrcY = -1;

    for (int y = yBegin; y < yEnd; ++y) {

        const int srcY =
            y * source.height / RESULT_HEIGHT;

        if (srcY != cachedSrcY) {

            const std::size_t srcRowOffset =
                static_cast<std::size_t>(srcY) *
                sourceRowBytes;

            auto* rowBytes =
                reinterpret_cast<unsigned char*>(rowBuffer.data());

            std::memcpy(
                rowBytes,
                source.pixels.data() + srcRowOffset,
                sourceRowBytes
            );

            rowBytes[sourceRowBytes] = 0;

            cachedSrcY = srcY;
        }

        const std::size_t dstRowOffset =
            static_cast<std::size_t>(y) *
            RESULT_WIDTH * CHANNELS;

        auto* dst =
            result.pixels.data() + dstRowOffset;

        int x = 0;

        for (; x + 8 <= RESULT_WIDTH; x += 8) {

            const __m256i xCoords = _mm256_setr_epi32(
                x, x + 1, x + 2, x + 3,
                x + 4, x + 5, x + 6, x + 7
            );

            __m256i srcX = _mm256_mullo_epi32(
                xCoords,
                sourceWidth
            );

            srcX = _mm256_srli_epi32(srcX, 10);

            const __m256i byteOffsets =
                _mm256_mullo_epi32(srcX, three);

            const __m256i pixels =
                _mm256_i32gather_epi32(
                    reinterpret_cast<const int*>(
                        rowBuffer.data()
                    ),
                    byteOffsets,
                    1
                );

            const __m256i rgb =
                _mm256_shuffle_epi8(
                    pixels,
                    shuffleMask
                );

            const __m128i low =
                _mm256_castsi256_si128(rgb);

            const __m128i high =
                _mm256_extracti128_si256(rgb, 1);

            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst + x * 3),
                low
            );

            _mm_storel_epi64(
                reinterpret_cast<__m128i*>(dst + x * 3 + 12),
                high
            );

            const uint32_t last4 =
                static_cast<uint32_t>(
                    _mm_cvtsi128_si32(
                        _mm_srli_si128(high, 8)
                    )
                );

            std::memcpy(
                dst + x * 3 + 20,
                &last4,
                4
            );
        }

        for (; x < RESULT_WIDTH; ++x) {

            const int srcX =
                x * source.width / RESULT_WIDTH;

            const std::size_t srcIndex =
                static_cast<std::size_t>(srcY) *
                sourceRowBytes +
                static_cast<std::size_t>(srcX) * CHANNELS;

            const std::size_t dstIndex =
                static_cast<std::size_t>(x) * CHANNELS;

            dst[dstIndex] =
                source.pixels[srcIndex];

            dst[dstIndex + 1] =
                source.pixels[srcIndex + 1];

            dst[dstIndex + 2] =
                source.pixels[srcIndex + 2];
        }
    }
}

static Image makeResizeResult()
{
    constexpr int RESULT_WIDTH = 1024;
    constexpr int RESULT_HEIGHT = 1024;
    constexpr int CHANNELS = 3;

    Image result;

    result.width = RESULT_WIDTH;
    result.height = RESULT_HEIGHT;
    result.channels = CHANNELS;

    result.pixels.resize(
        static_cast<std::size_t>(RESULT_WIDTH) *
        RESULT_HEIGHT * CHANNELS
    );

    return result;
}

Image resizeAVX2(const Image& source)
{
    Image result = makeResizeResult();

    resizeAVX2Rows(source, result, 0, result.height);

    return result;
}

Image resizeAVX2Mt(const Image& source, ThreadPool& thread_pool)
{
    Image result = makeResizeResult();

    parallelRanges(
        thread_pool,
        static_cast<std::size_t>(result.height),
        [&](std::size_t begin, std::size_t end) {
            resizeAVX2Rows(
                source, result,
                static_cast<int>(begin), static_cast<int>(end)
            );
        }
    );

    return result;
}

void processImageAVX2(const std::string& path)
{
    TIME_BLOCK("Total SIMD",
        Image image;

        TIME_BLOCK("Load image SIMD",
            image = loadImage(path)
        );

        Image resultImage;

        TIME_BLOCK("Resize image SIMD",
            resultImage = resizeAVX2(image)
        );

        TIME_BLOCK("Gaussian blur image SIMD",
            gaussianBlurAVX2(resultImage, generateGKernel())
        );

        TIME_BLOCK("Invert image SIMD",
            invertAVX2(resultImage)
        );

        TIME_BLOCK("Save image SIMD",
            saveImage(
                resultImage,
                "out-" + std::filesystem::path(path).filename().string()
            )
        );
    );
}

void processImageAVX2Mt(ThreadPool& thread_pool, const std::string& path)
{
    TIME_BLOCK("Total SIMD MT",
        Image image;

        TIME_BLOCK("Load image SIMD MT",
            image = loadImage(path)
        );

        Image resultImage;

        TIME_BLOCK("Resize image SIMD MT",
            resultImage = resizeAVX2Mt(image, thread_pool)
        );

        TIME_BLOCK("Gaussian blur image SIMD MT",
            gaussianBlurAVX2Mt(
                resultImage,
                generateGKernel(),
                thread_pool
            )
        );

        TIME_BLOCK("Invert image SIMD MT",
            invertAVX2Mt(resultImage, thread_pool)
        );

        TIME_BLOCK("Save image SIMD MT",
            saveImage(
                resultImage,
                "out-" + std::filesystem::path(path).filename().string()
            )
        );
    );
}
