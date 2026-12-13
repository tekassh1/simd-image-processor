#include "naive/processor.h"
#include "simd/processor.h"
#include "common/thread_pool.h"

#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <vector>
#include <string>
#include <thread>
#include <algorithm>
#include <optional>

struct Args {
	std::vector<std::string> input_files;
	bool isSimd{false};
    uint threadsNum{1};
};

void validateArgs(Args& args) {
    const unsigned int maxThreads = std::thread::hardware_concurrency();

    if (maxThreads > 0 && args.threadsNum > maxThreads) {
        std::cerr
            << "Warning: requested " << args.threadsNum
            << " threads, but system supports " << maxThreads
            << ". Limiting thread count to " << maxThreads << ".\n";

        args.threadsNum = maxThreads;
    }

    for (const auto& path : args.input_files) {
        if (!std::filesystem::is_regular_file(path)) {
            throw std::runtime_error(
                "File '" + path + "' doesn't exist or isn't a regular file!"
            );
        }
    }
}

Args parseArgs(Args& args, int argc, char* argv[]) {
    if (argc < 2) {
        throw std::runtime_error(
            "Usage: imgp [--simd] [--threads N] FILE..."
        );
    }

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);

        if (arg == "--simd") {
            args.isSimd = true;
        }
        else if (arg == "--threads") {
            if (i + 1 >= argc) {
                throw std::runtime_error(
                    "Missing value for --threads"
                );
            }

            try {
                const int threads = std::stoi(argv[++i]);

                if (threads <= 0) {
                    throw std::runtime_error(
                        "--threads must be greater than zero"
                    );
                }

                args.threadsNum = static_cast<uint>(threads);
            }
            catch (const std::invalid_argument&) {
                throw std::runtime_error(
                    "Invalid value for --threads"
                );
            }
            catch (const std::out_of_range&) {
                throw std::runtime_error(
                    "Thread count is out of range"
                );
            }
        }
        else {
            args.input_files.emplace_back(arg);
        }
    }

    if (args.input_files.empty()) {
        throw std::runtime_error("No input files specified");
    }

    validateArgs(args);

    return args;
}

int main(int argc, char* argv[]) {
	Args args;
	try
    {
		parseArgs(args, argc, argv);
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    
    std::optional<ThreadPool> thread_pool;

    if (args.threadsNum > 1) {
        thread_pool.emplace(args.threadsNum);
    }

    for (const auto& file : args.input_files) {
        if (args.isSimd && args.threadsNum > 1) {
            processImageAVX2Mt(*thread_pool, file);
        } else if (args.threadsNum > 1) {
            processImageNaiveMt(*thread_pool, file);
        } else if (args.isSimd) {
            processImageAVX2(file);
        } else {
            processImageNaive(file);
        }
    }
}
