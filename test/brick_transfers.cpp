// Observe runtime ATen events from eager and compiled MPS without changing
// Dynamo guards or dispatch keys. A copy is counted once at its destination.
#include <ATen/record_function.h>
#include <ATen/core/Tensor.h>
#include <atomic>
#include <cstring>

namespace {
std::atomic<int> phase{0};
std::atomic<long> counts[3][3]{};
at::CallbackHandle handle;

std::unique_ptr<at::ObserverContext> observe(const at::RecordFunction& event) {
    const char* name = event.name();
    auto args = event.inputs();
    if (args.empty() || !args[0].isTensor()) return nullptr;
    auto mps = [](const auto& v) { return v.isTensor() && v.toTensor().is_mps(); };
    if (args[0].toTensor().is_cpu()) {
        if (std::strcmp(name, "aten::copy_") == 0 && args.size() > 1 && mps(args[1]))
            ++counts[phase.load()][0];
    } else if (mps(args[0])) {
        if (!std::strcmp(name, "aten::_local_scalar_dense") ||
            !std::strcmp(name, "aten::equal") || !std::strcmp(name, "aten::allclose"))
            ++counts[phase.load()][1];
        if (!std::strcmp(name, "aten::nonzero") || !std::strcmp(name, "aten::masked_select") ||
            !std::strcmp(name, "aten::unique_dim") || !std::strcmp(name, "aten::_unique2") ||
            !std::strcmp(name, "aten::unique_consecutive"))
            ++counts[phase.load()][2];
    }
    return nullptr;
}
}

extern "C" void start_observing() {
    phase = 0;
    for (auto& row : counts) for (auto& count : row) count = 0;
    handle = at::addGlobalCallback(at::RecordFunctionCallback(&observe).needsInputs(true));
}
extern "C" void set_phase(int p) { phase = p; }
extern "C" void stop_observing() { at::removeCallback(handle); }
extern "C" long read_count(int p, int i) { return counts[p][i]; }

// Separate lifetime: every runBatch, including warmup and post-packet End.
// Count native events, including internal
// entry points too (any non-zero count fails the audit).
namespace {
std::atomic<long> direct{0}, decompositions{0};
at::CallbackHandle solver_handle;
std::unique_ptr<at::ObserverContext> solver_event(const at::RecordFunction& event) {
    const char* n = event.name();
    if (std::strstr(n, "svd") || std::strstr(n, "linalg_eig") ||
        std::strstr(n, "linalg_qr") || std::strstr(n, "geqrf") ||
        std::strstr(n, "aten::qr") || std::strstr(n, "linalg_ldl") ||
        std::strstr(n, "linalg_lu") || std::strstr(n, "cholesky") ||
        std::strstr(n, "lu_factor")) ++decompositions;
    else if ((std::strstr(n, "solve") && !std::strstr(n, "resolve")) ||
             std::strstr(n, "lstsq") || std::strstr(n, "pinv") ||
             std::strstr(n, "inverse") || std::strstr(n, "linalg_inv")) ++direct;
    return nullptr;
}
}
extern "C" void begin_solver_audit() {
    direct = 0;
    decompositions = 0;
    solver_handle = at::addGlobalCallback(at::RecordFunctionCallback(&solver_event));
}
extern "C" void end_solver_audit() { at::removeCallback(solver_handle); }
extern "C" long solver_count(int kind) { return kind == 0 ? direct.load() : decompositions.load(); }
