#include "common/g_kernel.h"

#include "common/constants.h"

#include <cmath>

std::vector<float> generateGKernel() {
	std::vector<float> kernel(KERNEL_SIZE);

	float sum = 0;

	for (std::size_t i = 0; i < KERNEL_SIZE; ++i) {
		const float di = static_cast<float>(i) - static_cast<float>(KERNEL_RADIUS);

		const float value = std::exp(
			-(di*di) /
			(2.0f * KERNEL_SIGMA * KERNEL_SIGMA));

		kernel[i] = value;
		sum += value;
	}

	for (float& value : kernel) {
        value /= sum;
    }

	return kernel;
}
