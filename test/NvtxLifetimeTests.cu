// NVTX lifetime tracking is opt-in (FIDESLIB_NVTX_LIFETIMES): off by default, the registry calls
// must return without querying the registered memory getters, since summing them over every live
// object made registration, release and size changes cost time proportional to the resident count.

#include <cstdint>
#include <cstdlib>

#include <gtest/gtest.h>

#include "CudaUtils.cuh"

namespace {

constexpr const char* kLabel = "NvtxLifetimeProbe";

// Opens a lifetime range, registers one object, refreshes it and tears everything down again,
// returning how many times the object's memory getter ran.
int GetterCallsForOneObject() {
    using namespace FIDESlib;
    int calls = 0;
    int object = 0;
    CudaNvtxStart(kLabel, LIFETIME);
    CudaNvtxLifetimeRegisterBytes(kLabel, &object, [&calls] {
        ++calls;
        return uint64_t{ 4096 };
    });
    CudaNvtxLifetimeRefresh(kLabel);
    CudaNvtxLifetimeUnregisterBytes(kLabel, &object);
    CudaNvtxStop(kLabel, LIFETIME);
    return calls;
}

} // namespace

TEST(NvtxLifetimes, OffByDefault) {
    if (std::getenv("FIDESLIB_NVTX_LIFETIMES") != nullptr)
        GTEST_SKIP() << "FIDESLIB_NVTX_LIFETIMES is set in this environment";
    EXPECT_FALSE(FIDESlib::CudaNvtxLifetimesEnabled());
    EXPECT_EQ(GetterCallsForOneObject(), 0);
}

TEST(NvtxLifetimes, OptInQueriesMemoryGetters) {
    // The setting is read once per process, so check it in a freshly started one.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    for (const char* value : { "1", "true", "ON", "yes" }) {
        SCOPED_TRACE(value);
        EXPECT_EXIT(
            {
                setenv("FIDESLIB_NVTX_LIFETIMES", value, 1);
                const bool tracked = FIDESlib::CudaNvtxLifetimesEnabled() && GetterCallsForOneObject() > 0;
                std::exit(tracked ? 0 : 1);
            },
            testing::ExitedWithCode(0), "");
    }
    EXPECT_EXIT(
        {
            setenv("FIDESLIB_NVTX_LIFETIMES", "0", 1);
            const bool untracked = !FIDESlib::CudaNvtxLifetimesEnabled() && GetterCallsForOneObject() == 0;
            std::exit(untracked ? 0 : 1);
        },
        testing::ExitedWithCode(0), "");
}
