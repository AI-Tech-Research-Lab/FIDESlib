#pragma once

#include "CryptoContext.hpp"
#include "Diagnostics.hpp"

namespace fideslib::memory {
class Session;
class Device;
struct Admission;

// Share one release boundary across nested C++ calls and wrapper operations
// that fetch device pointers and submit kernels directly.
class OperandScope {
  public:
    explicit OperandScope(CryptoContextImpl<DCRTPoly>& cc, const char* operation = __builtin_FUNCTION());
    ~OperandScope() noexcept(false);
    void output(const Ciphertext<DCRTPoly>& ct);
    void discover(CryptoContextImpl<DCRTPoly>& cc, const Plaintext& pt);
    void discover(CryptoContextImpl<DCRTPoly>& cc, const Ciphertext<DCRTPoly>& ct, bool hit);
    OperandScope(const OperandScope&) = delete;
    OperandScope& operator=(const OperandScope&) = delete;

  private:
    friend class fideslib::CryptoContextImpl<DCRTPoly>;
    OperationMeasurement measurement;
    Session* session = nullptr;
    Admission* admission = nullptr;
    Device* device = nullptr;
};
} // namespace fideslib::memory
