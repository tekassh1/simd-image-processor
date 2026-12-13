#pragma once

#include <chrono>
#include <iostream>

#define ENABLE_TIMERS 0

#if ENABLE_TIMERS

#define TIME_BLOCK(message, code)                         \
    do {                                                  \
        const auto timer_start =                          \
            std::chrono::steady_clock::now();             \
                                                          \
        code;                                             \
                                                          \
        const auto timer_end =                            \
            std::chrono::steady_clock::now();             \
                                                          \
        const std::chrono::duration<double> timer_elapsed = \
            timer_end - timer_start;                      \
                                                          \
        std::cout << message << ": "                      \
                  << timer_elapsed.count() << " s."       \
                  << std::endl;                           \
    } while (false)

#else

#define TIME_BLOCK(message, code) do { code; } while (false)

#endif
