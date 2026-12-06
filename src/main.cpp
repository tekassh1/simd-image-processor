#include "naive/processor.h"
#include "simd/processor.h"

#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <vector>
#include <string>

struct Args {
	std::vector<std::string> input_files;
	bool isSimd{false};
    bool isThreads{false};
    uint threadsNum = 0;
};

void validateArgs(const Args& args){
    for (const auto& path : args.input_files) {
        if (!std::filesystem::is_regular_file(path)){
            throw std::runtime_error(
                "File '" + path + "' doesn't exist or isn't a regular file!"
            );
        }
    }
}

Args parseArgs(Args& args, int argc, char* argv[]) {
	if (argc < 2) {
		throw std::runtime_error("Usage: imgp [--simd] FILE...");
	}

	if (std::string_view(argv[1]) == "--simd") {
		args.isSimd = true;
		if (argc < 3) {
			throw std::runtime_error("Usage: imgp [--simd] FILE...");
		}
	}

	const int start_index = args.isSimd ? 2 : 1;
	
	for (int i = start_index; i < argc; ++i) {
		args.input_files.emplace_back(argv[i]);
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

    for (const auto& file : args.input_files) {
        if (args.isSimd) {
            processImageAVX2(file);
        } else {
            processImageNaive(file);
        }
    }
}
