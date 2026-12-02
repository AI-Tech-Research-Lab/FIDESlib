#include <cstdlib>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "CudaUtils.cuh"

namespace {

__global__ void TrapKernel() {
    __trap();
}

void LaunchTrapKernel() {
    TrapKernel<<<1, 1>>>();
}

class CudaErrorDeathTest : public testing::Test {
  protected:
    void SetUp() override {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
    }
};

TEST_F(CudaErrorDeathTest, LastErrorExitsWithFailure) {
    EXPECT_EXIT(
        {
            cudaSetDevice(-1);
            CudaCheckErrorModNoSync;
        },
        testing::ExitedWithCode(EXIT_FAILURE), "Cuda failure .*CudaErrorTests.cu:[0-9]+:");
}

TEST_F(CudaErrorDeathTest, DeviceSynchronizationErrorExitsWithFailure) {
    EXPECT_EXIT(
        {
            LaunchTrapKernel();
            CudaCheckErrorMod;
        },
        testing::ExitedWithCode(EXIT_FAILURE), "Cuda failure .*CudaErrorTests.cu:[0-9]+:");
}

TEST_F(CudaErrorDeathTest, StreamSynchronizationErrorExitsWithFailure) {
    EXPECT_EXIT(
        {
            LaunchTrapKernel();
            CudaCheckErrorModMGPU;
        },
        testing::ExitedWithCode(EXIT_FAILURE), "Cuda failure .*CudaErrorTests.cu:[0-9]+:");
}

} // namespace
