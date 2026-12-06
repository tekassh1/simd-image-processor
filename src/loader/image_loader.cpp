#include "loader/image_loader.h"

#include "common/constants.h"

#include <stdexcept>

#include <jpeglib.h>
#include <setjmp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

struct JpegErrorManager {
    jpeg_error_mgr pub;
    jmp_buf setjmpBuffer;
    char message[JMSG_LENGTH_MAX];
};

void jpegErrorExit(j_common_ptr cinfo)
{
    auto* errorManager =
        reinterpret_cast<JpegErrorManager*>(cinfo->err);

    (*cinfo->err->format_message)(
        cinfo,
        errorManager->message
    );

    longjmp(errorManager->setjmpBuffer, 1);
}

Image loadImage(const std::string& path)
{
    Image image;

    FILE* file = std::fopen(path.c_str(), "rb");

    if (!file) {
        throw std::runtime_error(
            "Failed to open image: " + path
        );
    }

    jpeg_decompress_struct cinfo{};

    JpegErrorManager errorManager{};

    cinfo.err = jpeg_std_error(&errorManager.pub);
    errorManager.pub.error_exit = jpegErrorExit;
    errorManager.message[0] = '\0';

    volatile bool created = false;

    if (setjmp(errorManager.setjmpBuffer)) {

        if (created) {
            jpeg_destroy_decompress(&cinfo);
        }

        std::fclose(file);

        throw std::runtime_error(
            "JPEG decoding failed: " +
            std::string(errorManager.message)
        );
    }

    jpeg_create_decompress(&cinfo);
    created = true;

    jpeg_stdio_src(&cinfo, file);

    jpeg_read_header(&cinfo, TRUE);

    cinfo.out_color_space = JCS_RGB;

    jpeg_start_decompress(&cinfo);

    image.width = static_cast<int>(cinfo.output_width);
    image.height = static_cast<int>(cinfo.output_height);
    image.channels = IMAGE_CHANNELS;

    const std::size_t rowSize =
        static_cast<std::size_t>(image.width) *
        IMAGE_CHANNELS;

    image.pixels.resize(
        rowSize * static_cast<std::size_t>(image.height)
    );

    while (cinfo.output_scanline < cinfo.output_height) {

        JSAMPROW row = image.pixels.data() +
            static_cast<std::size_t>(cinfo.output_scanline) *
            rowSize;

        jpeg_read_scanlines(&cinfo, &row, 1);
    }

    jpeg_finish_decompress(&cinfo);

    jpeg_destroy_decompress(&cinfo);
    std::fclose(file);

    return image;
}

void saveImage(const Image& image, const std::string& path)
{
    const int success = stbi_write_bmp(
        path.data(),
        image.width,
        image.height,
        image.channels,
        image.pixels.data()
    );

    if (!success) {
        throw std::runtime_error("Failed to save image: " + path);
    }
}
