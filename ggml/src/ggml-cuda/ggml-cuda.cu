#if defined(__linux__)
#include <features.h>
#if defined(__GLIBC__)
#include <execinfo.h>
#endif
#endif
#include <unordered_map>
#include <unordered_set>
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/vq2.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/q8-dense.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
// hc-basalt.cu: Basalt's fused hyper-connection read (GGML_OP_DSV4_HC_PRE mode 2, LLAMA_HC_BASALT test port)
void ggml_cuda_op_hc_basalt(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_hc_basalt_supported(const ggml_tensor * op);
#include "ggml-cuda/hc-fused.cuh"
#include "../../../src/llama-prof.h"
static inline bool lc_big_graph_for_lap(const ggml_cgraph * g) { return g->n_nodes > 2000; }
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <set>
#include <cmath>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_REGISTER_HOST");
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        // GGML_CUDA_SPIN=1: spin in synchronize calls on every device (as Strata does), no wake-up latency after the wait
        static const bool spin_all = getenv("GGML_CUDA_SPIN") != nullptr && atoi(getenv("GGML_CUDA_SPIN")) != 0;
        if ((prop.major == 12 && prop.minor == 1) || spin_all) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
// tandem.cpp: the legacy pools (no VMM: ROCm by default) keep every buffer they allocated; after a long prompt they hold the
// batch's temporaries (Qwen4-35B, 16k prompt, RX 7900 XTX: ~1.4 GB), and an allocation outside the pool (a graph's compute
// buffer) then fails although the pool's cached buffers are free. ggml_cuda_leg_pools_flush() releases them (registry below)
struct ggml_cuda_pool_leg;
static std::mutex                        g_leg_pools_mutex;
static std::vector<ggml_cuda_pool_leg *> g_leg_pools;
static size_t ggml_cuda_leg_pools_flush(int device);

struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
        std::lock_guard<std::mutex> lock(g_leg_pools_mutex);
        g_leg_pools.push_back(this);
    }

    ~ggml_cuda_pool_leg() {
        {
            std::lock_guard<std::mutex> lock(g_leg_pools_mutex);
            g_leg_pools.erase(std::remove(g_leg_pools.begin(), g_leg_pools.end(), this), g_leg_pools.end());
        }
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// releases the cached (unused) buffers of every legacy pool on the device; returns the bytes released
static size_t ggml_cuda_leg_pools_flush(int device) {
    std::lock_guard<std::mutex> lock(g_leg_pools_mutex);
    size_t freed = 0;
    bool synced = false;
    for (ggml_cuda_pool_leg * p : g_leg_pools) {
        if (p->device != device || p->pool_size == 0) {
            continue;
        }
        if (!synced) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaDeviceSynchronize());
            synced = true;
        }
        const size_t before = p->pool_size;
        p->clear_pool();
        p->invalidate_cuda_graphs();
        freed += before - p->pool_size;
    }
    return freed;
}

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

// tandem.cpp: the live backend contexts, for ggml_backend_cuda_pool_trim (a draft model's context has its own pools)
static std::mutex                                     g_cuda_ctx_mtx;
static std::unordered_set<ggml_backend_cuda_context *> g_cuda_ctxs;

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {
    std::lock_guard<std::mutex> lk(g_cuda_ctx_mtx);
    g_cuda_ctxs.insert(this);
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && time_now - it->second->last_used_time >= 10'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    {
        std::lock_guard<std::mutex> lk(g_cuda_ctx_mtx);
        g_cuda_ctxs.erase(this);
    }
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (q8_dense.mem != nullptr) {
        CUDA_CHECK(cudaFree(q8_dense.mem));
    }
    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < 8; ++i) {
        if (gather_ev[i])   { CUDA_CHECK(cudaEventDestroy(gather_ev[i])); }
        if (gather_host[i]) { CUDA_CHECK(cudaFreeHost(gather_host[i])); }
    }
    for (int i = 0; i < 2; ++i) {
        if (pack_ev[i])   { CUDA_CHECK(cudaEventDestroy(pack_ev[i])); }
        if (pack_host[i]) { CUDA_CHECK(cudaFreeHost(pack_host[i])); }
        if (pack_dev[i])  { CUDA_CHECK(cudaFree(pack_dev[i])); }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_cuda_q8_dense_weights_changed();
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static void ggml_backend_cuda_vmm_buffer_free_buffer(ggml_backend_buffer_t buffer);

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer ||
           buffer->iface.free_buffer == ggml_backend_cuda_vmm_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// HIP: host-to-device copies from pageable memory go through a pinned ring of our own. HIP's own pageable path crawls on a
// file mapping whose pages keep being evicted (cfl1, ROCm 7.1, DS4.1 at 8x RAM: 8 MiB copies at 0.01 GB/s, the GPU at 1%;
// 3 GB/s when the pages stay cached). Pinned sources (host buffers, the arena) go direct. GGML_HIP_STAGE_H2D=0 = off.
#ifdef GGML_USE_HIP
struct ggml_hip_h2d_ring {
    static constexpr int    N    = 4;
    static constexpr size_t SLOT = 4u << 20;
    std::mutex   mtx;
    char       * slot[N] = {};
    hipEvent_t   ev[N]   = {};
    bool         used[N] = {};
    int          next    = 0;
};

static bool ggml_hip_h2d_stage_on() {
    static const bool on = !getenv("GGML_HIP_STAGE_H2D") || atoi(getenv("GGML_HIP_STAGE_H2D")) != 0;
    return on;
}

static bool ggml_hip_is_pinned(const void * p) {
    hipPointerAttribute_t attr;
    if (hipPointerGetAttributes(&attr, p) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return attr.type == hipMemoryTypeHost || attr.type == hipMemoryTypeDevice || attr.type == hipMemoryTypeManaged;
}

static void ggml_cuda_h2d(void * dst, const void * src, size_t size, cudaStream_t stream) {
    if (!ggml_hip_h2d_stage_on() || size == 0 || ggml_hip_is_pinned(src)) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream));
        return;
    }
    static ggml_hip_h2d_ring rings[GGML_CUDA_MAX_DEVICES];
    int device;
    CUDA_CHECK(hipGetDevice(&device));
    ggml_hip_h2d_ring & r = rings[device];
    std::lock_guard<std::mutex> lock(r.mtx);
    if (!r.slot[0]) {
        for (int k = 0; k < r.N; ++k) {
            CUDA_CHECK(hipHostMalloc((void **) &r.slot[k], r.SLOT, hipHostMallocDefault));
            CUDA_CHECK(hipEventCreateWithFlags(&r.ev[k], hipEventDisableTiming));
        }
    }
    for (size_t off = 0; off < size; off += r.SLOT) {
        const size_t n = std::min(r.SLOT, size - off);
        const int    k = r.next;
        r.next = (r.next + 1) % r.N;
        if (r.used[k]) {
            CUDA_CHECK(hipEventSynchronize(r.ev[k]));
        }
        memcpy(r.slot[k], (const char *) src + off, n);
        CUDA_CHECK(cudaMemcpyAsync((char *) dst + off, r.slot[k], n, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(hipEventRecord(r.ev[k], stream));
        r.used[k] = true;
    }
}
#else
static void ggml_cuda_h2d(void * dst, const void * src, size_t size, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream));
}
#endif // GGML_USE_HIP

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_h2d((char *) tensor->data + offset, data, size, cudaStreamPerThread);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err == cudaErrorMemoryAllocation) {
        // tandem.cpp: the legacy pools' cached temporaries may hold the memory (see g_leg_pools): release them and retry once
        (void)cudaGetLastError();
        const size_t freed = ggml_cuda_leg_pools_flush(buft_ctx->device);
        if (freed > 0) {
            static std::atomic<int> n_logged{0};
            if (n_logged++ < 4) {
                GGML_LOG_INFO("%s: allocating %.2f MiB on device %d: released %.2f MiB of cached pool buffers and retried\n", __func__,
                    size / 1024.0 / 1024.0, buft_ctx->device, freed / 1024.0 / 1024.0);
            }
            err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
        }
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

// tandem.cpp: a CUDA buffer on virtual memory (VMM) whose chunks can be released and mapped again at the same addresses, for
// the MoE cache's slot banks: a prompt batch's compute buffers borrow the physical memory of some slots, and the tensors and
// graphs that point into the banks stay valid. The usual buffer functions work on it (same context layout, dev_ptr = the
// reserved range); only freeing differs. Exported through the registry (ggml_backend_cuda_vmm_*); nullptr without VMM.
struct ggml_backend_cuda_vmm_buffer_context : ggml_backend_cuda_buffer_context {
    size_t chunk = 0, va_size = 0;
    std::vector<uint8_t>  mapped;  // [chunk] 1: physical memory mapped
    std::vector<uint32_t> run;     // [chunk] chunks of the allocation that starts here, 0: none does
    bool large = false;            // map long ranges in large allocations

    ggml_backend_cuda_vmm_buffer_context(int device) : ggml_backend_cuda_buffer_context(device, nullptr) {}
};

#if defined(GGML_USE_VMM)
static void ggml_cuda_vmm_unmap_chunks(ggml_backend_cuda_vmm_buffer_context * ctx, size_t c0, size_t c1);

static bool ggml_cuda_vmm_map_chunks(ggml_backend_cuda_vmm_buffer_context * ctx, size_t c0, size_t c1) {
    const int phys = ggml_cuda_get_physical_device(ctx->device);
    // large = true: allocations of 32 MiB, but single chunks at the end of a range, where the KV cache takes memory step by step: 4 GB lent to a 16k
    // prompt took ~1000 of each call, 50 ms (5070 Ti)
    const size_t n_max  = ctx->large ? std::max<size_t>(1, ((size_t) 32 << 20)/ctx->chunk) : 1;
    const size_t n_tail = ((size_t) 64 << 20)/ctx->chunk;
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = phys;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (size_t c = c0; c < c1; ) {
        if (ctx->mapped[c]) {
            ++c;
            continue;
        }
        size_t e = c;   // the run [c, e) of unmapped chunks
        while (e < c1 && !ctx->mapped[e]) {
            ++e;
        }
        const size_t beg = c;
        bool ok = true;
        size_t n_try = n_max;
        while (ok && c < e) {
            const size_t n = e - c >= n_try + n_tail ? n_try : 1;
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = phys;
            CUmemGenericAllocationHandle h;
            if (const CUresult r = cuMemCreate(&h, n*ctx->chunk, &prop, 0); r != CUDA_SUCCESS) {
                if (n > 1) {
                    n_try = n/2;
                    continue;
                }
                const char * es = nullptr;
                cuGetErrorString(r, &es);
                GGML_LOG_ERROR("%s: cuMemCreate of chunk %zu (%zu MiB) failed: %s\n", __func__, c, ctx->chunk >> 20, es ? es : "?");
                (void) cudaGetLastError();
                ok = false;
                break;
            }
            ok = cuMemMap((CUdeviceptr) ctx->dev_ptr + c*ctx->chunk, n*ctx->chunk, 0, h, 0) == CUDA_SUCCESS;
            CU_CHECK(cuMemRelease(h));
            if (ok) {
                std::fill(ctx->mapped.begin() + c, ctx->mapped.begin() + c + n, 1);
                ctx->run[c] = (uint32_t) n;
                c += n;
            }
        }
        if (c > beg && cuMemSetAccess((CUdeviceptr) ctx->dev_ptr + beg*ctx->chunk, (c - beg)*ctx->chunk, &access, 1) != CUDA_SUCCESS) {
            ggml_cuda_vmm_unmap_chunks(ctx, beg, c);
            return false;
        }
        if (!ok) {
            return false;
        }
    }
    return true;
}

// the allocation around chunk c (not its first) becomes single chunks with the same contents: only whole allocations can be unmapped. GPU idle
static void ggml_cuda_vmm_split(ggml_backend_cuda_vmm_buffer_context * ctx, size_t c) {
    size_t b = c;
    while (ctx->run[b] == 0) {
        GGML_ASSERT(b > 0 && ctx->mapped[b]);
        --b;
    }
    const size_t n = ctx->run[b];
    GGML_ASSERT(b + n > c);
    char * p = (char *) ctx->dev_ptr + b*ctx->chunk;
    std::vector<char> tmp(n*ctx->chunk);
    CUDA_CHECK(cudaMemcpy(tmp.data(), p, tmp.size(), cudaMemcpyDeviceToHost));
    CU_CHECK(cuMemUnmap((CUdeviceptr) p, tmp.size()));
    std::fill(ctx->mapped.begin() + b, ctx->mapped.begin() + b + n, 0);
    ctx->run[b] = 0;
    const bool large = ctx->large;
    ctx->large = false;
    const bool ok = ggml_cuda_vmm_map_chunks(ctx, b, b + n);   // the memory just given back
    ctx->large = large;
    GGML_ASSERT(ok && "VMM buffer: a split allocation could not be mapped again");
    CUDA_CHECK(cudaMemcpy(p, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
    // from pageable memory the call returns when the data is staged, not when it has arrived; the caller unmaps some of these chunks next (5060 Ti at
    // PCIe 4.0 x4, 2027-01-02: every second run died with an illegal memory access at a prompt's start)
    CUDA_CHECK(cudaDeviceSynchronize());
}

static void ggml_cuda_vmm_unmap_chunks(ggml_backend_cuda_vmm_buffer_context * ctx, size_t c0, size_t c1) {
    if (c0 < c1 && ctx->mapped[c0] && ctx->run[c0] == 0) {
        ggml_cuda_vmm_split(ctx, c0);
    }
    if (c0 < c1 && c1 < ctx->mapped.size() && ctx->mapped[c1] && ctx->run[c1] == 0) {
        ggml_cuda_vmm_split(ctx, c1);
    }
    for (size_t c = c0; c < c1; ) {
        const size_t n = ctx->mapped[c] ? ctx->run[c] : 0;
        if (n == 0) {
            GGML_ASSERT(!ctx->mapped[c]);
            ++c;
            continue;
        }
        GGML_ASSERT(c + n <= c1);
        CU_CHECK(cuMemUnmap((CUdeviceptr) ctx->dev_ptr + c*ctx->chunk, n*ctx->chunk));
        std::fill(ctx->mapped.begin() + c, ctx->mapped.begin() + c + n, 0);
        ctx->run[c] = 0;
        c += n;
    }
}
#endif

static void ggml_backend_cuda_vmm_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_cuda_q8_dense_weights_changed();
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
#if defined(GGML_USE_VMM)
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    ggml_cuda_vmm_unmap_chunks(ctx, 0, ctx->mapped.size());
    CU_CHECK(cuMemAddressFree((CUdeviceptr) ctx->dev_ptr, ctx->va_size));
#endif
    ctx->dev_ptr = nullptr;   // the base destructor's cudaFree(nullptr) is a no-op
    delete ctx;
}

// compute capability of a buffer type's device, 100*major + 10*minor (610: Pascal, 700: Volta); an AMD value on HIP builds
static int ggml_backend_cuda_buft_cc(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && ggml_backend_buft_is_cuda(buft) ?
        ggml_cuda_info().devices[((ggml_backend_cuda_buffer_type_context *) buft->context)->device].cc : 0;
}

// the chunk size of the VMM buffers of buft's device (a multiple of the granularity, ~32 MiB), 0: no VMM
static size_t ggml_backend_cuda_vmm_chunk(ggml_backend_buffer_type_t buft) {
#if defined(GGML_USE_VMM)
    if (buft == nullptr || !ggml_backend_buft_is_cuda(buft)) {
        return 0;
    }
    const int device = ((ggml_backend_cuda_buffer_type_context *) buft->context)->device;
    const auto & dev = ggml_cuda_info().devices[device];
    if (!dev.vmm || dev.vmm_granularity == 0) {
        return 0;
    }
    const size_t g = dev.vmm_granularity;
    // 4 MiB: each lending bank pads to a chunk (32 MiB chunks over Qwen3.8's 5 lending groups took 320 MiB unbudgeted)
    return std::max<size_t>(1, ((size_t) 4 << 20)/g)*g;
#else
    GGML_UNUSED(buft);
    return 0;
#endif
}

static ggml_backend_buffer_t ggml_backend_cuda_vmm_buffer_alloc(ggml_backend_buffer_type_t buft, size_t size) {
#if defined(GGML_USE_VMM)
    const size_t chunk = ggml_backend_cuda_vmm_chunk(buft);
    if (chunk == 0 || size == 0) {
        return nullptr;
    }
    const int device = ((ggml_backend_cuda_buffer_type_context *) buft->context)->device;
    ggml_cuda_set_device(device);
    auto * ctx = new ggml_backend_cuda_vmm_buffer_context(device);
    ctx->chunk   = chunk;
    ctx->va_size = (size + chunk - 1)/chunk*chunk;
    CUdeviceptr va = 0;
    if (const CUresult r = cuMemAddressReserve(&va, ctx->va_size, 0, 0, 0); r != CUDA_SUCCESS) {
        const char * es = nullptr;
        cuGetErrorString(r, &es);
        GGML_LOG_ERROR("%s: cuMemAddressReserve of %zu MiB failed: %s\n", __func__, ctx->va_size >> 20, es ? es : "?");
        (void) cudaGetLastError();
        ctx->dev_ptr = nullptr;
        delete ctx;
        return nullptr;
    }
    ctx->dev_ptr = (void *) va;
    ctx->mapped.assign(ctx->va_size/chunk, 0);
    ctx->run.assign(ctx->va_size/chunk, 0);
    if (!ggml_cuda_vmm_map_chunks(ctx, 0, ctx->mapped.size())) {
        GGML_LOG_ERROR("%s: mapping %.2f MiB on device %d failed\n", __func__, size/1048576.0, device);
        ggml_cuda_vmm_unmap_chunks(ctx, 0, ctx->mapped.size());
        CU_CHECK(cuMemAddressFree(va, ctx->va_size));
        ctx->dev_ptr = nullptr;
        delete ctx;
        return nullptr;
    }
    ggml_backend_buffer_i iface = ggml_backend_cuda_buffer_interface;
    iface.free_buffer = ggml_backend_cuda_vmm_buffer_free_buffer;
    return ggml_backend_buffer_init(buft, iface, ctx, size);
#else
    GGML_UNUSED(buft);
    GGML_UNUSED(size);
    return nullptr;
#endif
}

// release (map = false) or map again (map = true) the chunks inside [offset, offset + size) of a VMM buffer: a chunk partly
// outside the range is left alone. Returns the bytes released / mapped; mapped memory is not cleared
static size_t ggml_backend_cuda_vmm_buffer_remap(ggml_backend_buffer_t buffer, size_t offset, size_t size, bool map) {
#if defined(GGML_USE_VMM)
    if (buffer == nullptr || buffer->iface.free_buffer != ggml_backend_cuda_vmm_buffer_free_buffer) {
        return 0;
    }
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    const size_t c0 = (offset + ctx->chunk - 1)/ctx->chunk;
    const size_t c1 = std::min((offset + size)/ctx->chunk, ctx->mapped.size());
    if (c1 <= c0) {
        return 0;
    }
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (map) {
        if (!ggml_cuda_vmm_map_chunks(ctx, c0, c1)) {
            return 0;
        }
    } else {
        ggml_cuda_vmm_unmap_chunks(ctx, c0, c1);
    }
    return (c1 - c0)*ctx->chunk;
#else
    GGML_UNUSED(buffer); GGML_UNUSED(offset); GGML_UNUSED(size); GGML_UNUSED(map);
    return 0;
#endif
}

// long ranges are released and mapped again for each prompt: map them in large pieces from now on. GGML_CUDA_VMM_LARGE=0: off
static void ggml_backend_cuda_vmm_buffer_set_large(ggml_backend_buffer_t buffer) {
#if defined(GGML_USE_VMM)
    static const bool on = getenv("GGML_CUDA_VMM_LARGE") == nullptr || atoi(getenv("GGML_CUDA_VMM_LARGE")) != 0;
    if (on && buffer != nullptr && buffer->iface.free_buffer == ggml_backend_cuda_vmm_buffer_free_buffer) {
        ((ggml_backend_cuda_vmm_buffer_context *) buffer->context)->large = true;
    }
#else
    GGML_UNUSED(buffer);
#endif
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_HOST_ANON 1
#endif

#ifdef GGML_CUDA_HOST_ANON
// Large pinned host buffers as private anonymous memory registered with CUDA. cudaMallocHost returns a shared mapping
// (/dev/zero) of 4 KiB pages, and the kernel's memory compaction does not see that such pages are pinned: once free memory is
// fragmented, kcompactd unmaps and fails to migrate them over and over (400k pages/s, 1M TLB shootdowns/s, all cores
// interrupted for seconds; seen on Linux 6.8 with 20 GiB of experts in 64 GB of RAM). It skips pinned private pages, and those
// can be huge pages. GGML_CUDA_HOST_ANON=0: always cudaMallocHost
static std::mutex g_cuda_host_anon_mu;
static std::unordered_map<void *, size_t> g_cuda_host_anon;

static void * ggml_cuda_host_anon_malloc(size_t size) {
    static const bool on = getenv("GGML_CUDA_HOST_ANON") == nullptr || atoi(getenv("GGML_CUDA_HOST_ANON")) != 0;
    if (!on || size < ((size_t) 256 << 20)) {
        return nullptr;
    }
    const size_t huge = (size_t) 2 << 20;
    const size_t n = (size + huge - 1) & ~(huge - 1);
    // 2 MiB aligned: map one huge page more and give the ends back
    char * raw = (char *) mmap(nullptr, n + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return nullptr;
    }
    char * p = (char *) (((uintptr_t) raw + huge - 1) & ~(uintptr_t) (huge - 1));
    if (p > raw) {
        munmap(raw, p - raw);
    }
    if (raw + huge > p) {
        munmap(p + n, raw + huge - p);
    }
#ifdef MADV_DONTDUMP
    // not in a core dump: a crash with ~100 GB of experts here made the crash handler (apport) copy them into the last free RAM
    madvise(p, n, MADV_DONTDUMP);
#endif
    // huge pages only with room to spare: their faults reclaim and compact when memory is short
    size_t avail = 0;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[128];
        unsigned long long kb;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail = (size_t) kb*1024;
                break;
            }
        }
        fclose(f);
    }
    if (avail >= n + ((size_t) 8 << 30)) {
        madvise(p, n, MADV_HUGEPAGE);
    }
    void * dev = nullptr;
    if (cudaHostRegister(p, n, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        (void)cudaGetLastError();
        munmap(p, n);
        return nullptr;
    }
    // the buffer's users may pass host addresses to the device, as with cudaMallocHost: both must be the same
    if (cudaHostGetDevicePointer(&dev, p, 0) != cudaSuccess || dev != p) {
        (void)cudaGetLastError();
        cudaHostUnregister(p);
        munmap(p, n);
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_cuda_host_anon_mu);
    g_cuda_host_anon[p] = n;
    return p;
}

static bool ggml_cuda_host_anon_free(void * p) {
    size_t n = 0;
    {
        std::lock_guard<std::mutex> lock(g_cuda_host_anon_mu);
        const auto it = g_cuda_host_anon.find(p);
        if (it == g_cuda_host_anon.end()) {
            return false;
        }
        n = it->second;
        g_cuda_host_anon.erase(it);
    }
    CUDA_CHECK(cudaHostUnregister(p));
    munmap(p, n);
    return true;
}
#endif

// freed pinned buffers of 1 to 256 MiB, kept for the next one of about that size: a prompt's compute buffers replace the decode's and
// back, and pinning 100 MiB takes ~15 ms. GGML_CUDA_HOST_KEEP_MIB=N: at most N MiB (default 256, 0: off)
static size_t ggml_cuda_host_keep_max() {
    static const size_t n = (size_t) (getenv("GGML_CUDA_HOST_KEEP_MIB") ? std::max(0, atoi(getenv("GGML_CUDA_HOST_KEEP_MIB"))) : 256) << 20;
    return n;
}
struct ggml_cuda_host_kept { void * p; size_t size; };
static std::mutex g_cuda_host_keep_mu;
static std::vector<ggml_cuda_host_kept> g_cuda_host_keep;            // free
static std::unordered_map<void *, size_t> g_cuda_host_keep_size;    // in use: allocated size

static void * ggml_cuda_host_keep_take(size_t size) {
    std::lock_guard<std::mutex> lock(g_cuda_host_keep_mu);
    int best = -1;
    for (int i = 0; i < (int) g_cuda_host_keep.size(); ++i) {
        const auto & k = g_cuda_host_keep[i];
        if (k.size >= size && k.size/2 <= size && (best < 0 || k.size < g_cuda_host_keep[best].size)) {
            best = i;
        }
    }
    if (best < 0) {
        return nullptr;
    }
    const auto k = g_cuda_host_keep[best];
    g_cuda_host_keep.erase(g_cuda_host_keep.begin() + best);
    g_cuda_host_keep_size[k.p] = k.size;
    return k.p;
}

// true: kept. The oldest make room
static bool ggml_cuda_host_keep_give(void * p) {
    std::vector<void *> drop;
    {
        std::lock_guard<std::mutex> lock(g_cuda_host_keep_mu);
        const auto it = g_cuda_host_keep_size.find(p);
        if (it == g_cuda_host_keep_size.end()) {
            return false;
        }
        g_cuda_host_keep.push_back({ p, it->second });
        g_cuda_host_keep_size.erase(it);
        size_t sum = 0;
        for (const auto & k : g_cuda_host_keep) {
            sum += k.size;
        }
        while (sum > ggml_cuda_host_keep_max()) {
            sum -= g_cuda_host_keep.front().size;
            drop.push_back(g_cuda_host_keep.front().p);
            g_cuda_host_keep.erase(g_cuda_host_keep.begin());
        }
    }
    for (void * d : drop) {
        CUDA_CHECK(cudaFreeHost(d));
    }
    return true;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (ggml_cuda_host_keep_give(buffer->context)) {
        return;
    }
#ifdef GGML_CUDA_HOST_ANON
    if (ggml_cuda_host_anon_free(buffer->context)) {
        return;
    }
#endif
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

#ifdef GGML_CUDA_HOST_ANON
    if (void * p = ggml_cuda_host_anon_malloc(size)) {
        return p;
    }
#endif

    const bool keep = size >= ((size_t) 1 << 20) && size <= ggml_cuda_host_keep_max();
    if (keep) {
        if (void * p = ggml_cuda_host_keep_take(size)) {
            return p;
        }
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    if (keep) {
        std::lock_guard<std::mutex> lock(g_cuda_host_keep_mu);
        g_cuda_host_keep_size[ptr] = size;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);
    // GGML_CUDA_HOST_DEBUG=1: pinned allocations of 16 MiB and more, with their callers
    static const bool host_dbg = getenv("GGML_CUDA_HOST_DEBUG") != nullptr;
    if (host_dbg && size >= ((size_t) 16 << 20)) {
        fprintf(stderr, "lc-host-alloc %zu MiB\n", size >> 20);
#if defined(__linux__) && defined(__GLIBC__)
        void * bt[12];
        backtrace_symbols_fd(bt, backtrace(bt, 12), 2);
#endif
    }

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue or cuBLASLt fp8 fold),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    return false;
}

// a MUL_MAT_ID with ids outside [0, ne02) (GGML_MUL_MAT_ID_RANGED_PARAM): only MMQ skips those, so it is picked whenever it can run
static bool ggml_cuda_mul_mat_id_ranged(const ggml_tensor * dst) {
    return dst->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(dst, GGML_MUL_MAT_ID_RANGED_PARAM) != 0;
}

// VQ2 experts past MMVQ's batch sizes: vq2-mm.cu (GGML_CUDA_VQ2_MM=0: the synchronous fallback, for comparisons)
static bool ggml_cuda_mul_mat_id_use_vq2_mm(const ggml_tensor * dst, const int cc) {
    static const bool on = !getenv("GGML_CUDA_VQ2_MM") || atoi(getenv("GGML_CUDA_VQ2_MM")) != 0;
    return on && dst->src[0]->type == GGML_TYPE_VQ2 && dst->src[1]->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_cuda_vq2_mm_id_available(cc);
}

// llama-moe: few-row MMQ counts the pairs of each expert in shared memory, so its ids must lie in [0, ne02): not for a
// ranged op (ids of other expert ranges) or experts read in place from host memory (GPU fetch, negative ids)
static bool ggml_cuda_mul_mat_id_use_mmq_few(const ggml_tensor * dst, const int cc) {
    return !ggml_cuda_mul_mat_id_ranged(dst) && ggml_cuda_moe_fetch_host(dst->src[0]) == nullptr &&
        ggml_cuda_should_use_mmq_few(dst->src[0], dst->src[1], dst->src[2], dst, cc);
}

static bool ggml_cuda_mul_mat_id_use_mmq(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    // ne11 = 1 and an unbounded expert count pass every batch-size heuristic: true iff MMQ supports the type on this device
    return ggml_cuda_mul_mat_id_ranged(dst) ? ggml_cuda_should_use_mmq(src0->type, cc, 1, INT64_MAX) :
        ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2]);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_mul_mat_id_use_mmq_few(dst, cc)) {
        return false;
    }

    if (ggml_cuda_mul_mat_id_use_mmq(dst, cc) || ggml_cuda_mul_mat_id_use_vq2_mm(dst, cc)) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_mul_mat_id_use_mmq_few(dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_mul_mat_id_use_mmq(dst, cc)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (ggml_cuda_mul_mat_id_use_vq2_mm(dst, cc)) {
            ggml_cuda_mul_mat_vq2_id(ctx, src0, src1, ids, dst);
            return false;
        }

        // MMF writes every pair: a ranged op (ids out of range must keep their dst rows) takes the fallback below
        if (!ggml_cuda_mul_mat_id_ranged(dst) && src1->type == GGML_TYPE_F32 &&
                ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // a ranged op (GGML_MUL_MAT_ID_RANGED_PARAM): pairs with ids out of [0, ne02) are skipped and keep their dst rows. They are
    // read from dst into the sorted output's tail first, so the final scatter writes them back unchanged
    const int64_t ne_computed = ids_to_sorted_host.size();
    std::vector<int32_t> skipped_rows;
    if (ne_computed != ne_get_rows) {
        GGML_ASSERT(ggml_cuda_mul_mat_id_ranged(dst) && "ids out of [0, ne02) need a ranged MUL_MAT_ID");
        GGML_ASSERT(nb2 == ne1*nb1);
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t e = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                if (e < 0 || e >= ne02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = (int32_t) (ne_computed + skipped_rows.size());
                    skipped_rows.push_back((int32_t) (i12*ne1 + iex));
                }
            }
        }
        GGML_ASSERT(ne_computed + (int64_t) skipped_rows.size() == ne_get_rows);
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());
    ids_to_sorted_host.insert(ids_to_sorted_host.end(), skipped_rows.begin(), skipped_rows.end());

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), ids_to_sorted_host.size());
    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), ids_to_sorted_host.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + ne_computed;
    const int32_t * ids_skipped     = ids_buf_dev.ptr + ne_computed + ne_get_rows;

    if (ne_computed > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_computed, 1, 1, sizeof(int32_t), ne_computed*sizeof(int32_t), ne_computed*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_computed*ne10*ts_src1_sorted, ne_computed*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }
    if (!skipped_rows.empty()) {
        const int64_t n_skip = skipped_rows.size();
        get_rows_cuda(dst->data, dst->type, ids_skipped, (char *) dst_sorted.ptr + ne_computed*ne0*ts_dst_sorted, type_dst_sorted,
            ne0, nb1, n_skip*nb1, n_skip*nb1,
            n_skip, 1, 1, sizeof(int32_t), n_skip*sizeof(int32_t), n_skip*sizeof(int32_t),
            ne0*ts_dst_sorted, n_skip*ne0*ts_dst_sorted, n_skip*ne0*ts_dst_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
static __global__ void mul_mat_scale_dense(float * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] *= *(const float *) ((const char *) scale + si);
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
static __global__ void mul_mat_scale_id(float * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] *= *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride);
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float       * dst_d   = (float       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (per_expert) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : scale->nb[0]);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

#if defined(GGML_USE_HIP)
#define cudaEventCreate       hipEventCreate
#define cudaEventElapsedTime  hipEventElapsedTime
#define cudaEventQuery        hipEventQuery
#define cudaErrorNotSupported hipErrorNotSupported
#endif

// the GPU's clock in ns and a short pause, for the spin waits below (ROCm has no %globaltimer; its wall clock runs at
// 100 MHz on RDNA2/3, hipDeviceAttributeWallClockRate)
static __device__ __forceinline__ uint64_t moe_gpu_ns() {
#if defined(GGML_USE_HIP)
    return wall_clock64()*10;
#else
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

static __device__ __forceinline__ void moe_gpu_pause(const uint32_t ns) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED(ns);
    __builtin_amdgcn_s_sleep(2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    GGML_UNUSED(ns); // __nanosleep needs Volta+; Pascal spins
#else
    __nanosleep(ns);
#endif
}

// see ggml_host_add: one thread polls the flag in pinned host memory, then the add reads the data from host memory
static __global__ void k_host_add_wait(volatile uint32_t * flag) {
    ggml_cuda_pdl_lc();   // k_host_add starts now and waits on the GPU
    const uint32_t seen = flag[1];
    uint64_t t0, t;
    t0 = moe_gpu_ns();
    t = t0;
    uint32_t v;
    while ((v = flag[0]) == seen) {
        moe_gpu_pause(200);
        t = moe_gpu_ns();
        if (t - t0 > 2000000000ull) {
            flag[3] = flag[3] + 1;
            break;
        }
    }
    flag[1] = v;
    flag[2] = (uint32_t) (t - t0);
    __threadfence_system();
}

// GGML_CUDA_L2_WARM: block 0 is k_host_add_wait; the other blocks read the weights that the graph uses next, in the order of
// use, so that they are in L2 when the CPU is done (the memory bus is idle here). Block 0 stops them when the flag comes; what
// they have read by then is what the next kernels read first. Real loads: on Blackwell the prefetch instruction gains little.
struct l2_warm_args { const uint4 * p[16]; size_t n16[16]; int n; uint32_t * stop; };
static __global__ void k_host_add_wait_warm(volatile uint32_t * flag, const l2_warm_args w) {
    volatile uint32_t * stop = w.stop;
    ggml_cuda_pdl_lc();
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            const uint32_t seen = flag[1];
            const uint64_t t0 = moe_gpu_ns();
            uint64_t t = t0;
            uint32_t v;
            while ((v = flag[0]) == seen) {
                moe_gpu_pause(200);
                t = moe_gpu_ns();
                if (t - t0 > 2000000000ull) {
                    flag[3] = flag[3] + 1;
                    break;
                }
            }
            *stop = 1;
            flag[1] = v;
            flag[2] = (uint32_t) (t - t0);
            __threadfence_system();
        }
        return;
    }
    const size_t step = (size_t) (gridDim.x - 1)*blockDim.x;
    const size_t i0   = (size_t) (blockIdx.x - 1)*blockDim.x + threadIdx.x;
    uint32_t acc = 0;
    int k = 0;
    for (int r = 0; r < w.n; ++r) {
        const volatile uint32_t * p = (const volatile uint32_t *) w.p[r];
        for (size_t i = i0; i < w.n16[r]; i += step) {
            if ((k++ & 3) == 0 && *stop != 0) {
                return;
            }
            acc ^= p[4*i]; // one word of each 16 bytes
        }
    }
    if (acc == 0x5bd1e995u) {
        w.stop[1] = acc; // keeps the loads
    }
}

static __global__ void k_host_add(const float * a, const volatile float * data, float * dst, const int64_t n, uint32_t * stop) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (i == 0 && stop != nullptr) {
        *stop = 0; // for the next k_host_add_wait_warm
    }
    if (i < n) {
        dst[i] = a[i] + data[i];
    }
}

// see ggml_host_add_rows: a block holds 256 elements of one row; only the marked rows are read over the link
// the marks are a kernel argument: read from host memory while uploads fill the link they took ~1 ms a layer
struct host_add_rows_mask { uint32_t bits[64]; };
static __global__ void k_host_add_rows(const float * a, const volatile float * data, float * dst, const int64_t n, const int row, const host_add_rows_mask mask,
        uint32_t * stop) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (i == 0 && stop != nullptr) {
        *stop = 0; // for the next k_host_add_wait_warm
    }
    const int r = (int) (i/row);
    if (i < n) {
        dst[i] = (mask.bits[r >> 5] >> (r & 31)) & 1 ? a[i] + data[i] : a[i];
    }
}

// doorbell late pass: per control block, the event recorded after its late uploads on the second stream (see ggml_moe_doorbell)
static std::unordered_map<const void *, cudaEvent_t> & ggml_cuda_moe_db_join() {
    static std::unordered_map<const void *, cudaEvent_t> m;
    return m;
}
static cudaEvent_t ggml_cuda_moe_db_event(const void * key) {
    auto & m = ggml_cuda_moe_db_join();
    auto it = m.find(key);
    if (it == m.end()) {
        cudaEvent_t ev;
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        it = m.emplace(key, ev).first;
    }
    return it->second;
}
static constexpr int GGML_CUDA_MOE_DB_STREAM = GGML_CUDA_MAX_STREAMS - 1;
// late uploads forked and not yet joined: a chunked graph capture must not end while any is open
static int ggml_cuda_moe_db_open = 0;

static void ggml_cuda_op_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    uint64_t p[2];
    memcpy(p, dst->op_params, sizeof(p));
    const float * data = (const float *) (uintptr_t) p[0];
    uint32_t    * flag = (uint32_t *) (uintptr_t) p[1];
    const int64_t n = ggml_nelements(dst);
    cudaStream_t stream = ctx.stream();
    if (data == nullptr) {
        // the late pass's join: wait for the layer's late uploads, pass a through
        CUDA_CHECK(cudaStreamWaitEvent(stream, ggml_cuda_moe_db_event(flag), 0));
        ggml_cuda_moe_db_open = std::max(0, ggml_cuda_moe_db_open - 1);
        CUDA_CHECK(cudaMemcpyAsync(dst->data, dst->src[0]->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    uint32_t * stop = nullptr;
    if (ctx.l2_warm.n > 0) {
        if (ctx.l2_warm_stop == nullptr) {
            CUDA_CHECK(cudaMalloc(&ctx.l2_warm_stop, 2*sizeof(uint32_t))); // the first k_host_add clears it
        }
        stop = ctx.l2_warm_stop;
        l2_warm_args w = {};
        for (int r = 0; r < ctx.l2_warm.n; ++r) {
            w.p[r]   = (const uint4 *) ctx.l2_warm.p[r];
            w.n16[r] = ctx.l2_warm.n16[r];
        }
        w.n    = ctx.l2_warm.n;
        w.stop = stop;
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        k_host_add_wait_warm<<<1 + 4*nsm, 256, 0, stream>>>(flag, w);
    } else {
        k_host_add_wait<<<1, 1, 0, stream>>>(flag);
    }
    if (ggml_get_op_params_i32(dst, 4) != 0 && ggml_nrows(dst) <= 64*32) {
        host_add_rows_mask mask = {};
        for (int64_t r = 0; r < ggml_nrows(dst); ++r) {
            mask.bits[r >> 5] |= (uint32_t) (flag[4 + r] != 0) << (r & 31);
        }
        ggml_cuda_kernel_launch_own(k_host_add_rows, ggml_cuda_kernel_launch_params(dim3((n + 255)/256), dim3(256), (size_t) 0, stream), (const float *) dst->src[0]->data, data,
            (float *) dst->data, n, (int) dst->ne[0], mask, stop);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_kernel_launch_own(k_host_add, ggml_cuda_kernel_launch_params(dim3((n + 255)/256), dim3(256), (size_t) 0, stream), (const float *) dst->src[0]->data, data, (float *) dst->data, n, stop);
    CUDA_CHECK(cudaGetLastError());
}

// see ggml_moe_doorbell. Kernel 1 (one block): writes ids, x, w into the pinned control block, rings (req = ack + 1), waits for
// the host's answer, then copies it (the slots of ids and the upload list) to the device in one parallel read. Kernel 2 (many
// blocks): the uploads, read from pinned host memory by the SMs (16-byte loads where aligned). The block's addresses are kernel
// arguments: every read of host memory is a PCIe round trip
// miss split: the constant fields of ggml_moe_db as a kernel argument (the reads of the block are PCIe round trips)
struct moe_db_split { int n, first, nb; uint64_t src[4], dst[4], esz[4]; };
static constexpr int MOE_DB_SPLIT_IDS = 128;
static __global__ void k_moe_doorbell(volatile ggml_moe_db * vdb, int32_t * h_ids, float * h_x, float * h_w, const volatile uint32_t * h_ans,
        const int32_t * ids, const float * x, const float * w, const int n_ids, const int n_x, const int n_tok, const int n_used,
        const int slots_cap, const int max_fill, const int n_ans, const int late_k, int32_t * dst,
        int32_t * h_pred, const int32_t * pred, const int pred_k, const int n_pred,
        const int dp_arg, const uint64_t dp_map_arg, const int32_t dp_zero_arg, const moe_db_split sp) {
    const int tid = threadIdx.x;
    ggml_cuda_pdl_sync();
    for (int i = tid; i < n_ids; i += blockDim.x) {
        h_ids[i] = ids[i];
    }
    if (h_pred != nullptr) {   // the next layer's predicted experts (k, n, ids); n = 0 when this graph has none
        if (tid == 0) {
            h_pred[0] = pred_k;
            h_pred[1] = pred != nullptr ? n_pred : 0;
        }
        if (pred != nullptr) {
            for (int i = tid; i < n_pred; i += blockDim.x) {
                h_pred[2 + i] = pred[i];
            }
        }
    }
    if (x != nullptr) {
        if ((n_x & 3) == 0) {
            for (int i = tid; i < n_x/4; i += blockDim.x) {
                ((float4 *) h_x)[i] = ((const float4 *) x)[i];
            }
        } else {
            for (int i = tid; i < n_x; i += blockDim.x) {
                h_x[i] = x[i];
            }
        }
        for (int i = tid; i < n_ids; i += blockDim.x) {
            h_w[i] = w[i];
        }
    }
    // device plan: the slots come from the layer's slot map (pinned host memory, read once per id in parallel), the host only
    // gets the misses' work; no wait for the answer
    __shared__ uint32_t dp;
    __shared__ uint64_t dp_map;
    __shared__ int32_t  dp_zero;
    if (tid == 0) {
        // dp_arg >= 0: the device plan's fields came as arguments (set once at the cache's start; GGML_CUDA_MOE_DP_ARGS=0: read
        // them here). Each read of the pinned control block is a PCIe round trip (3 in a row: ~3 x 2-5 us on a x4 link)
        if (dp_arg >= 0) {
            dp      = dp_arg && x != nullptr;
            dp_map  = dp_map_arg;
            dp_zero = dp_zero_arg;
        } else {
            dp      = vdb->dp_on && x != nullptr;
            dp_map  = vdb->dp_map;
            dp_zero = (int32_t) vdb->dp_zero;
        }
    }
    __syncthreads();
    if (dp) {
        const volatile int32_t * map = (const volatile int32_t *) (uintptr_t) dp_map;
        volatile uint32_t * ans = (volatile uint32_t *) h_ans;
        if (sp.n > 0 && n_ids <= MOE_DB_SPLIT_IDS) {
            // the missed experts (distinct, in the order of ids); every ceil(1/share)-th or so goes to a spare slot
            __shared__ int32_t sid[MOE_DB_SPLIT_IDS], ssl[MOE_DB_SPLIT_IDS];
            __shared__ uint8_t sfirst[MOE_DB_SPLIT_IDS];
            __shared__ float share;
            if (tid < n_ids) {
                sid[tid] = ids[tid];
                ssl[tid] = map[ids[tid]];
            } else if (tid == n_ids) {
                share = vdb->sp_share;   // beside the map's reads, not after them
            }
            __syncthreads();
            if (tid < n_ids) {
                bool f = ssl[tid] < 0;
                for (int j = 0; j < tid && f; ++j) {
                    f = sid[j] != sid[tid];
                }
                sfirst[tid] = f;
            }
            __syncthreads();
            if (tid == 0) {
                int m = 0;
                for (int i = 0; i < n_ids; ++i) {
                    m += sfirst[i];
                }
                int g = (int) (m*share + 0.5f);
                g = g < sp.n ? g : sp.n;
                uint32_t * scratch = (uint32_t *) (dst + ((n_ids + 1) & ~1));
                ggml_moe_db_fill * fill = (ggml_moe_db_fill *) (scratch + 2);
                int k = 0;
                for (int i = 0; i < n_ids && k < g; ++i) {
                    if (sfirst[i]) {
                        const int32_t s = sp.first + k++;
                        for (int j = i; j < n_ids; ++j) {
                            if (ssl[j] < 0 && sid[j] == sid[i]) {
                                ssl[j] = s;
                            }
                        }
                        for (int b = 0; b < sp.nb; ++b) {
                            fill->src = sp.src[b] + (uint64_t) sid[i]*sp.esz[b];
                            fill->dst = sp.dst[b] + (uint64_t) s*sp.esz[b];
                            fill->n   = sp.esz[b];
                            ++fill;
                        }
                    }
                }
                scratch[0] = (uint32_t) (k*sp.nb);
            }
            __syncthreads();
            if (tid < n_ids) {
                const int32_t v = ssl[tid] >= 0 ? ssl[tid] : dp_zero;
                dst[tid] = v;
                ans[tid] = (uint32_t) v;
            }
        } else {
            for (int i = tid; i < n_ids; i += blockDim.x) {
                const int32_t s = map[ids[i]];
                const int32_t v = s >= 0 ? s : dp_zero;
                dst[i] = v;
                ans[i] = (uint32_t) v;
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    __shared__ uint32_t ok;
    if (dp) {
        if (tid == 0) {
            const uint32_t r = vdb->ack + 1;
            vdb->n_tok  = n_tok;
            vdb->n_used = n_used;
            vdb->hyb    = 1;
            vdb->n_fill = 0;
            vdb->wait_ns = 0;
            __threadfence_system();
            vdb->req = r;
            __threadfence_system();
            // no uploads in this mode (but the miss split's): an empty upload list for k_moe_db_upload
            if (!(sp.n > 0 && n_ids <= MOE_DB_SPLIT_IDS)) {
                uint32_t * scratch = (uint32_t *) (dst + ((n_ids + 1) & ~1));
                scratch[0] = 0;
            }
        }
        return;
    }
    if (tid == 0) {
        const uint32_t r = vdb->ack + 1;
        vdb->n_tok  = n_tok;
        vdb->n_used = n_used;
        vdb->hyb    = x != nullptr;
        vdb->n_fill = late_k;
        __threadfence_system();
        vdb->req = r;
        __threadfence_system();
        uint64_t t0, t;
        t0 = moe_gpu_ns();
        t = t0;
        ok = 1;
        while (vdb->ack != r) {
            moe_gpu_pause(64);
            t = moe_gpu_ns();
            if (t - t0 > 2000000000ull) {
                vdb->timeouts = vdb->timeouts + 1;
                ok = 0;
                break;
            }
        }
        vdb->wait_ns = (uint32_t) (t - t0);
        __threadfence();
    }
    __syncthreads();
    // the answer: slots [slots_cap], then n_fill, pad and the uploads (and the late section), all read at once
    uint32_t * scratch = (uint32_t *) (dst + ((n_ids + 1) & ~1));
    const int i_late = slots_cap + 2 + 6*max_fill; // n_late's word
    for (int i = tid; i < n_ans; i += blockDim.x) {
        const uint32_t v = h_ans[i];
        if (i < n_ids) {
            dst[i] = ok ? (int32_t) v : 0;
        } else if (i >= slots_cap) {
            scratch[i - slots_cap] = ok || (i != slots_cap && (late_k == 0 || i != i_late)) ? v : 0;
        }
    }
}

static __global__ void k_moe_db_upload(const uint32_t * scratch) {
    const uint32_t n_fill = scratch[0];
    const ggml_moe_db_fill * fill = (const ggml_moe_db_fill *) (scratch + 2);
    const uint64_t i0 = (uint64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t) gridDim.x*blockDim.x;
    for (uint32_t f = 0; f < n_fill; ++f) {
        const uint64_t src = fill[f].src, dst = fill[f].dst, n = fill[f].n;
        if (((src | dst | n) & 15) == 0) {
            const uint4 * s = (const uint4 *) src;
            uint4 * d = (uint4 *) dst;
            const uint64_t n16 = n/16;
            uint64_t i = i0;
            for (; i + 3*stride < n16; i += 4*stride) {
                const uint4 a = s[i], b = s[i + stride], c = s[i + 2*stride], e = s[i + 3*stride];
                d[i] = a; d[i + stride] = b; d[i + 2*stride] = c; d[i + 3*stride] = e;
            }
            for (; i < n16; i += stride) {
                d[i] = s[i];
            }
        } else {
            const uint8_t * s = (const uint8_t *) src;
            uint8_t * d = (uint8_t *) dst;
            for (uint64_t i = i0; i < n; i += stride) {
                d[i] = s[i];
            }
        }
    }
}

static void * ggml_backend_cuda_host_ptr_device(const void * p);
static void ggml_cuda_op_moe_doorbell(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    uint64_t p;
    memcpy(&p, dst->op_params, sizeof(p));
    ggml_moe_db * db = (ggml_moe_db *) (uintptr_t) p;
    char * base = (char *) db;
    const int n_used = dst->op_params[2];
    const ggml_tensor * ids = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * w   = dst->src[2];
    const ggml_tensor * pr  = dst->src[3];
    const int n_ids = (int) ggml_nelements(ids);
    GGML_ASSERT(n_ids <= (int) db->slots_cap);
    cudaStream_t stream = ctx.stream();
    int32_t * d = (int32_t *) dst->data;
    const int late_k = dst->op_params[3] ? (int) db->pad[0] : 0;
    const int max_fill = (int) db->max_fill;
    const int n_ans = (int) db->slots_cap + (late_k > 0 ? 4 + 12*max_fill + 16*late_k : 2 + 6*max_fill);
    static const bool dp_args = !getenv("GGML_CUDA_MOE_DP_ARGS") || atoi(getenv("GGML_CUDA_MOE_DP_ARGS")) != 0;
    moe_db_split sp = {};
    if (db->dp_on && x != nullptr && late_k == 0 && n_ids < 256) {
        sp.n = (int) db->sp_n; sp.first = (int) db->sp_first; sp.nb = (int) db->sp_nb;
        for (int b = 0; b < sp.nb; ++b) {
            sp.src[b] = (uint64_t) (uintptr_t) ggml_backend_cuda_host_ptr_device((const void *) (uintptr_t) db->sp_src[b]);
            sp.dst[b] = db->sp_dst[b];
            sp.esz[b] = db->sp_esz[b];
        }
    }
    ggml_cuda_kernel_launch_own(k_moe_doorbell, ggml_cuda_kernel_launch_params(dim3(1), dim3(256), (size_t) 0, stream), db, (int32_t *) (base + db->ids_off), (float *) (base + db->x_off), (float *) (base + db->w_off),
        (const uint32_t *) (base + db->ans_off), (const int32_t *) ids->data, x ? (const float *) x->data : nullptr,
        w ? (const float *) w->data : nullptr, n_ids, x ? (int) ggml_nelements(x) : 0, n_ids/n_used, n_used, db->slots_cap, max_fill, n_ans, late_k, d,
        db->pad[1] ? (int32_t *) (base + db->pad[1]) : nullptr, pr ? (const int32_t *) pr->data : nullptr,
        pr ? (int) pr->ne[0] : 0, pr ? (int) ggml_nelements(pr) : 0,
        dp_args ? (int) (db->dp_on != 0) : -1, dp_args ? (uint64_t) db->dp_map : 0, dp_args ? (int32_t) db->dp_zero : 0, sp);
    if (dp_args && db->dp_on && x != nullptr && late_k == 0 && sp.n == 0) {
        // device plan: no uploads in the window (the swaps copy on their own stream), the upload kernel would only read an empty list
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static const int n_blocks = [] {
        const char * s = getenv("GGML_CUDA_MOE_DB_BLOCKS");
        return s ? std::max(1, atoi(s)) : 256;
    }();
    const uint32_t * scratch = (const uint32_t *) (d + ((n_ids + 1) & ~1));
    k_moe_db_upload<<<n_blocks, 256, 0, stream>>>(scratch);
    if (late_k > 0) {
        // the late uploads on a second stream, after the early ones: the first pass runs meanwhile; the late pass's join
        // (ggml_host_add with data NULL) waits for the event
        static const int n_blocks_late = [] {
            const char * s = getenv("GGML_CUDA_MOE_DB_LATE_BLOCKS");
            return s ? std::max(1, atoi(s)) : 32;
        }();
        static cudaEvent_t fork[GGML_CUDA_MAX_DEVICES] = {};
        if (!fork[ctx.device]) {
            CUDA_CHECK(cudaEventCreateWithFlags(&fork[ctx.device], cudaEventDisableTiming));
        }
        cudaStream_t aux = ctx.stream(ctx.device, GGML_CUDA_MOE_DB_STREAM);
        CUDA_CHECK(cudaEventRecord(fork[ctx.device], stream));
        CUDA_CHECK(cudaStreamWaitEvent(aux, fork[ctx.device], 0));
        k_moe_db_upload<<<n_blocks_late, 256, 0, aux>>>(scratch + 2 + 6*max_fill);
        CUDA_CHECK(cudaEventRecord(ggml_cuda_moe_db_event(db), aux));
        ggml_cuda_moe_db_open++;
    }
    CUDA_CHECK(cudaGetLastError());
}

// see ggml_get_rows_host: one block per row, rows of IQ4_NL read from mapped host memory, dequantized like the CPU's
// dequantize_row_iq4_nl (y[j] = d*kvalues[qs[j] & 15], y[j + 16] = d*kvalues[qs[j] >> 4]) for any row length (CUDA's
// get_rows takes IQ4_NL rows only in multiples of 256)
static __global__ void k_get_rows_host_iq4_nl(const char * w, const size_t nb1, const int64_t ne0, const int32_t * ids, float * dst, const size_t nb_dst1) {
    const int64_t r = blockIdx.x;
    const block_iq4_nl * row = (const block_iq4_nl *) (w + (size_t) ids[r]*nb1);
    float * y = (float *) ((char *) dst + r*nb_dst1);
    for (int64_t i = threadIdx.x; i < ne0; i += blockDim.x) {
        const block_iq4_nl & b = row[i/QK4_NL];
        const int j = i % QK4_NL;
        const uint8_t q = b.qs[j % (QK4_NL/2)];
        y[i] = __half2float(b.d)*kvalues_iq4nl[j < QK4_NL/2 ? (q & 0xf) : (q >> 4)];
    }
}

static int ggml_cuda_gated_norm_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
static int ggml_cuda_norm_mul_q8_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
static int ggml_cuda_gdn_out_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
static void * ggml_backend_cuda_host_ptr_device(const void * p);
static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT: {
                const bool scale_folded = ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_MUL_MAT_ID: {
                const bool scale_folded = ggml_cuda_mul_mat_id(ctx, dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            if (ggml_get_op_params_i32(dst, 1) == 2) {
                ggml_cuda_op_hc_basalt(ctx, dst);   // hc-basalt.cu (LLAMA_HC_BASALT)
            } else {
                ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            }
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_HOST_ADD:
            ggml_cuda_op_host_add(ctx, dst);
            break;
        case GGML_OP_MOE_DOORBELL:
            ggml_cuda_op_moe_doorbell(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_HOST:
            {
                uint64_t p, nb1, ne0;
                memcpy(&p,   dst->op_params + 0, sizeof(p));
                memcpy(&nb1, dst->op_params + 2, sizeof(nb1));
                memcpy(&ne0, dst->op_params + 4, sizeof(ne0));
                const ggml_tensor * ids = dst->src[0];
                const int64_t n = ggml_nelements(ids);
                // the device address of the table: for memory registered with cudaHostRegister it differs from the host address
                // where cudaDevAttrCanUseHostPointerForRegisteredMem is 0 (seen on a Pascal card under Windows/WDDM)
                const void * w = ggml_backend_cuda_host_ptr_device((const void *) (uintptr_t) p);
                if (w == nullptr) {
                    w = (const void *) (uintptr_t) p;
                }
                if ((ggml_type) dst->op_params[6] == GGML_TYPE_IQ4_NL) {
                    k_get_rows_host_iq4_nl<<<n, 128, 0, ctx.stream()>>>((const char *) w, (size_t) nb1, (int64_t) ne0,
                        (const int32_t *) ids->data, (float *) dst->data, dst->nb[1]);
                    break;
                }
                get_rows_cuda(w, (ggml_type) dst->op_params[6], (const int32_t *) ids->data, dst->data, GGML_TYPE_F32,
                    (int64_t) ne0, (size_t) nb1, (size_t) nb1*n, (size_t) nb1*n,
                    n, 1, 1, sizeof(int32_t), n*sizeof(int32_t), n*sizeof(int32_t),
                    dst->nb[1], dst->nb[2], dst->nb[3], ctx.stream());
            }
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    ggml_cuda_h2d((char *) tensor->data + offset, data, size, cuda_ctx->stream());
}

// packed upload of many small host inputs: the host packs them (with a descriptor table) into a pinned staging slot, one
// H2D copy moves the slot, one kernel scatters it to the tensors. Returns false (nothing queued) when it does not apply.
struct ggml_cuda_pack_desc { char * dst; uint32_t off; uint32_t n; };
static constexpr size_t GGML_CUDA_PACK_CAP = 4u << 20;

static __global__ void k_unpack_inputs(const char * __restrict__ stage, const ggml_cuda_pack_desc * __restrict__ desc) {
    const ggml_cuda_pack_desc d = desc[blockIdx.x];
    const char * src = stage + d.off;
    uint32_t i = 0;
    if ((((uintptr_t) d.dst) & 15) == 0) {
        for (i = 16*threadIdx.x; i + 16 <= d.n; i += 16*blockDim.x) {
            *(int4 *) (d.dst + i) = *(const int4 *) (src + i);
        }
        i = d.n & ~15u;
    }
    for (uint32_t j = i + threadIdx.x; j < d.n; j += blockDim.x) {
        d.dst[j] = src[j];
    }
}

static bool ggml_backend_cuda_set_tensors_packed(ggml_backend_t backend, int n, ggml_tensor * const * dst, const void * const * src,
        const size_t * size) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    const size_t hdr = ((size_t) n*sizeof(ggml_cuda_pack_desc) + 15) & ~(size_t) 15;
    size_t total = hdr;
    for (int i = 0; i < n; ++i) {
        ggml_backend_buffer_t buf = dst[i]->view_src ? dst[i]->view_src->buffer : dst[i]->buffer;
        if (buf == nullptr || buf->buft != ggml_backend_cuda_buffer_type(ctx->device) || size[i] > UINT32_MAX) {
            return false;
        }
        total += (size[i] + 15) & ~(size_t) 15;
    }
    if (n <= 0 || total > GGML_CUDA_PACK_CAP) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    const int k = ctx->pack_i;
    if (ctx->pack_host[k] == nullptr) {
        CUDA_CHECK(cudaMallocHost((void **) &ctx->pack_host[k], GGML_CUDA_PACK_CAP));
        CUDA_CHECK(cudaMalloc((void **) &ctx->pack_dev[k], GGML_CUDA_PACK_CAP));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx->pack_ev[k], cudaEventDisableTiming));
    } else {
        // the slot's previous copy has to be done before the host writes it again (normally long ago)
        CUDA_CHECK(cudaEventSynchronize(ctx->pack_ev[k]));
    }
    char * h = ctx->pack_host[k];
    ggml_cuda_pack_desc * desc = (ggml_cuda_pack_desc *) h;
    size_t off = hdr;
    for (int i = 0; i < n; ++i) {
        desc[i] = { (char *) dst[i]->data, (uint32_t) off, (uint32_t) size[i] };
        memcpy(h + off, src[i], size[i]);
        off += (size[i] + 15) & ~(size_t) 15;
    }
    cudaStream_t stream = ctx->stream();
    CUDA_CHECK(cudaMemcpyAsync(ctx->pack_dev[k], h, total, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(ctx->pack_ev[k], stream));
    k_unpack_inputs<<<n, 128, 0, stream>>>(ctx->pack_dev[k], (const ggml_cuda_pack_desc *) ctx->pack_dev[k]);
    CUDA_CHECK(cudaGetLastError());
    ctx->pack_i ^= 1;
    return true;
}

// tandem.cpp: many copies in one kernel, for the MoE large-batch expert copies (sched_copy_experts): each descriptor copies
// n bytes from src (device memory, or pinned host memory the device reads in place over PCIe: SM loads) to dst (device memory).
// One launch per expert range instead of one cudaMemcpyAsync per run of experts (pcbox1 5090: 0.6-0.9 MB copies ran at 21-26
// GB/s on a 42 GB/s link). The descriptors stay in a ring of 8 pinned buffers that the kernel reads in place; a buffer is
// written again only after its kernel is done. Returns false (nothing queued) if n is out of range.
struct ggml_cuda_gather_desc { const char * src; char * dst; uint64_t n; };
static constexpr int GGML_CUDA_GATHER_CAP = 8192;

static __global__ void k_gather_copy(const ggml_cuda_gather_desc * __restrict__ desc) {
    const ggml_cuda_gather_desc d = desc[blockIdx.y];
    const uint64_t i0     = (uint64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t) gridDim.x*blockDim.x;
    if ((((uintptr_t) d.src | (uintptr_t) d.dst | d.n) & 15) == 0) {
        const uint4 * s = (const uint4 *) d.src;
        uint4 * o = (uint4 *) d.dst;
        const uint64_t n16 = d.n/16;
        uint64_t i = i0;
        for (; i + 3*stride < n16; i += 4*stride) {
            const uint4 a = s[i], b = s[i + stride], c = s[i + 2*stride], e = s[i + 3*stride];
            o[i] = a; o[i + stride] = b; o[i + 2*stride] = c; o[i + 3*stride] = e;
        }
        for (; i < n16; i += stride) {
            o[i] = s[i];
        }
    } else {
        for (uint64_t i = i0; i < d.n; i += stride) {
            d.dst[i] = d.src[i];
        }
    }
}

static bool ggml_backend_cuda_gather_copy(ggml_backend_t backend, int n, void * const * dst, const void * const * src, const size_t * size) {
    if (n <= 0 || n > GGML_CUDA_GATHER_CAP) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    const int k = ctx->gather_i;
    if (ctx->gather_host[k] == nullptr) {
        CUDA_CHECK(cudaMallocHost((void **) &ctx->gather_host[k], GGML_CUDA_GATHER_CAP*sizeof(ggml_cuda_gather_desc)));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx->gather_ev[k], cudaEventDisableTiming));
    } else {
        CUDA_CHECK(cudaEventSynchronize(ctx->gather_ev[k]));
    }
    ggml_cuda_gather_desc * d = (ggml_cuda_gather_desc *) ctx->gather_host[k];
    uint64_t biggest = 0;
    for (int i = 0; i < n; ++i) {
        d[i] = { (const char *) src[i], (char *) dst[i], (uint64_t) size[i] };
        biggest = std::max<uint64_t>(biggest, size[i]);
    }
    // blocks per descriptor: ~64 KiB each for the largest copy, at most 16
    const int bx = (int) std::clamp<uint64_t>(biggest/(64*1024), 1, 16);
    cudaStream_t stream = ctx->stream();
    k_gather_copy<<<dim3(bx, n), 256, 0, stream>>>(d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ctx->gather_ev[k], stream));
    ctx->gather_i = (k + 1) % 8;
    return true;
}

// tandem.cpp: drop the backend's memory pools (their physical memory goes back to the device; they grow again on demand).
// Between graphs nothing holds a pool allocation. The MoE cache's lent slots are mapped again after a prompt batch whose
// temporaries grew the pool (pcbox1 5090, Qwen3.8 at ubatch 4096: the slots could not be mapped back without this)
// Every context on the device: a draft model's (MTP head) context processes the same prompt with its own pools, and its growth
// left no room after the slots were mapped back (Qwen4-35B + MTP head, 16 GB card, -c 163840: out of memory at the first decode
// after an 8k prompt, issue #11). The contexts run one after another (speculative decoding), and the device is synchronized first
static void ggml_backend_cuda_pool_trim(ggml_backend_t backend) {
    const int device = ((ggml_backend_cuda_context *) backend->context)->device;
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::lock_guard<std::mutex> lk(g_cuda_ctx_mtx);
    for (ggml_backend_cuda_context * ctx : g_cuda_ctxs) {
        if (ctx->device != device) {
            continue;
        }
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
                ctx->pools[d][s].reset();
            }
        }
#ifdef USE_CUDA_GRAPH
        // captured graphs hold the addresses of pool temporaries: capture them again
        ctx->cuda_graphs.clear();
#endif
    }
}

#if defined(GGML_USE_HIP) && !defined(cudaMemcpyDefault)
#define cudaMemcpyDefault hipMemcpyDefault
#endif

// tandem.cpp: whether everything before the event is done, without waiting
static bool ggml_backend_cuda_event_done(ggml_backend_event_t event) {
    return cudaEventQuery((cudaEvent_t) event->context) == cudaSuccess;
}

// tandem.cpp: n bytes from src (device, pinned or pageable host memory: UVA) to device memory dst on the backend's stream
// (the MoE prompt copies on a second stream, overlapped with the compute of the previous expert range)
static void ggml_backend_cuda_copy_ptr_async(ggml_backend_t backend, void * dst, const void * src, size_t n) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, ctx->stream()));
}

// tandem.cpp: n copies (device, pinned or pageable host sources: UVA) to device memory on the backend's stream in one call
// (cudaMemcpyBatchAsync, CUDA 13+, preferring overlap with compute; else one cudaMemcpyAsync each). The MoE layer
// streaming queues ~1000 copies a layer: one at a time they filled the queue and blocked the issuing thread
static void ggml_backend_cuda_copy_batch_async(ggml_backend_t backend, size_t n, void * const * dst, const void * const * src, const size_t * size) {
    if (n == 0) {
        return;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    // CUDA 13+ only: a CUDA 12.9 build on a GTX 1080 Ti (driver 580) locked up the driver on the first long prompt with
    // the batched copy, and ran clean without it (2026-12-16). CUDA 12 builds copy one at a time
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    static const bool batch_off = getenv("GGML_CUDA_NO_MEMCPY_BATCH") != nullptr;
    if (!batch_off) {
        cudaMemcpyAttributes attr = {};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
        size_t idx = 0;
        const cudaError_t err = cudaMemcpyBatchAsync(dst, src, size, n, &attr, &idx, 1, ctx->stream());
        if (err == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(dst[i], src[i], size[i], cudaMemcpyDefault, ctx->stream()));
    }
}

// the device's address of host memory p (pinned or registered and mapped), nullptr if the device cannot read it in place
static void * ggml_backend_cuda_host_ptr_device(const void * p) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(p);
    return nullptr;   // the gather copies are opt-in and untested there: the per-run copies
#else
    cudaPointerAttributes a = {};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return a.type == cudaMemoryTypeHost ? a.devicePointer : nullptr;
#endif
}

// tandem.cpp test build (LLAMA_MOE_FETCHK=1, not for release): fetch_blobs_kernel copied verbatim from Strata v0.2.28
// engine/src/kernels/cuda/verify_kernels.cu (MIT License, Copyright (c) Niko1221). *n blobs of per*16 bytes each, from
// src[k] (pinned host memory, read by the SMs over PCIe) to dst2[k] (or dst + k*per). src, n and dst2 must be readable by
// the device (pinned host memory works through UVA).
__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per, const unsigned long long* __restrict__ dst2) {
    const long long total = (long long) *n * per;
    long long kd = -1;
    uint4* d = nullptr;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        if (k != kd) {   // the blob's target, read once per blob a thread visits
            kd = k;
            d = dst2 != nullptr && dst2[k] != 0 ? (uint4*) dst2[k] : dst + k * per;
        }
        d[off] = ((const uint4*) src[k])[off];
    }
}

// launch as Strata does (48*8 blocks of 256) on the backend's stream; blob_bytes must be a multiple of 16
static void ggml_backend_cuda_moe_fetch_blobs(ggml_backend_t backend, const unsigned long long * src, const int32_t * n,
                                              void * dst, size_t blob_bytes, const unsigned long long * dst2) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    static const int nb = getenv("LLAMA_MOE_FETCHK_BLOCKS") ? atoi(getenv("LLAMA_MOE_FETCHK_BLOCKS")) : 48 * 8;
    fetch_blobs_kernel<<<nb, 256, 0, ctx->stream()>>>(src, n, (uint4 *) dst, (long long) (blob_bytes / 16), dst2);
    CUDA_CHECK(cudaGetLastError());
}

// packed read back of a few small device tensors into pinned host memory: one kernel writes them all through the mapped
// pointers (PCIe posted writes) instead of one D2H copy each (each a blit kernel on HIP, ~2 us apiece on the critical path
// of the MoE routing read back). The host reads them after synchronizing the stream. false (nothing queued): not applicable.
struct ggml_cuda_rb_args { const char * src[8]; char * dst[8]; uint32_t n[8]; };

static __global__ void k_pack_readback(const ggml_cuda_rb_args a) {
    const char * src = a.src[blockIdx.x];
    char       * dst = a.dst[blockIdx.x];
    const uint32_t n = a.n[blockIdx.x];
    uint32_t i = 0;
    if (((((uintptr_t) src) | ((uintptr_t) dst)) & 15) == 0) {
        for (i = 16*threadIdx.x; i + 16 <= n; i += 16*blockDim.x) {
            *(int4 *) (dst + i) = *(const int4 *) (src + i);
        }
        i = n & ~15u;
    }
    for (uint32_t j = i + threadIdx.x; j < n; j += blockDim.x) {
        dst[j] = src[j];
    }
}

static bool ggml_backend_cuda_get_tensors_packed(ggml_backend_t backend, int n, const ggml_tensor * const * src, void * const * dst,
        const size_t * size) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (n <= 0 || n > 8) {
        return false;
    }
    ggml_cuda_rb_args a = {};
    for (int i = 0; i < n; ++i) {
        ggml_backend_buffer_t buf = src[i]->view_src ? src[i]->view_src->buffer : src[i]->buffer;
        if (buf == nullptr || buf->buft != ggml_backend_cuda_buffer_type(ctx->device) || size[i] > UINT32_MAX) {
            return false;
        }
        void * d = nullptr;
        if (cudaHostGetDevicePointer(&d, dst[i], 0) != cudaSuccess || d == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        a.src[i] = (const char *) src[i]->data;
        a.dst[i] = (char *) d;
        a.n[i]   = (uint32_t) size[i];
    }
    ggml_cuda_set_device(ctx->device);
    k_pack_readback<<<n, 256, 0, ctx->stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    if (ggml_backend_buffer_get_usage(buf_dst) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8_dense_weights_changed();
    }
    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // ggml_host_add_rows: the row marks are a kernel argument read at launch, a replayed graph would use the captured batch's
        if (node->op == GGML_OP_HOST_ADD && ggml_get_op_params_i32(node, 4) != 0) {
            use_cuda_graph = false;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // GGML_CUDA_GRAPH_KEY_SHAPE: one CUDA graph per graph shape (node count, output width), so graphs of different
    // batch sizes (speculative verify windows) don't evict each other; the key is only a map key, never dereferenced
    static const bool by_shape = getenv("GGML_CUDA_GRAPH_KEY_SHAPE") != nullptr && atoi(getenv("GGML_CUDA_GRAPH_KEY_SHAPE")) != 0;
    // GGML_CUDA_GRAPH_KEY_STRUCT=1: key by the graph's content (per node: op, shape, name, data address and the sources' data
    // addresses) instead of the first node's struct address, so a graph rebuilt identically (new ggml_tensor structs, e.g. the
    // decode graph after every prompt) finds its CUDA graph again instead of a warmup + capture per split. A false match is
    // caught by ggml_cuda_graph_update_required (re-capture), never computed wrong. Memoized per graph uid.
    static const bool by_struct = getenv("GGML_CUDA_GRAPH_KEY_STRUCT") != nullptr && atoi(getenv("GGML_CUDA_GRAPH_KEY_STRUCT")) != 0;
    if (by_struct && cgraph->n_nodes > 0) {
        thread_local std::unordered_map<uint64_t, uintptr_t> memo;
        if (cgraph->uid != 0) {
            auto it = memo.find(cgraph->uid);
            if (it != memo.end()) {
                return (const void *) it->second;
            }
        }
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); h *= 1099511628211ull; };
        mix((uint64_t) cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            mix((uint64_t) n->op);
            mix((uint64_t) n->type);
            for (int d = 0; d < GGML_MAX_DIMS; ++d) mix((uint64_t) n->ne[d]);
            mix((uint64_t) (uintptr_t) n->data);
            for (const char * c = n->name; *c; ++c) mix((uint64_t) (unsigned char) *c);
            for (int j = 0; j < GGML_MAX_SRC; ++j) mix(n->src[j] ? (uint64_t) (uintptr_t) n->src[j]->data : 0);
        }
        const uintptr_t k = (uintptr_t) (h | 1);
        if (getenv("LC_GKEY_DUMP") && strcmp(cgraph->nodes[0]->name, getenv("LC_GKEY_DUMP")) == 0) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * n = cgraph->nodes[i];
                fprintf(stderr, "lc-gdump uid %llu i %d %s %s data %p", (unsigned long long) cgraph->uid, i, ggml_op_desc(n), n->name, n->data);
                for (int j = 0; j < GGML_MAX_SRC; ++j) if (n->src[j]) fprintf(stderr, " s%d %s %p", j, n->src[j]->name, n->src[j]->data);
                fprintf(stderr, "\n");
            }
        }
        if (getenv("LC_GKEY_DBG")) {
            uint64_t ha = 1469598103934665603ull, hd = ha, hs = ha, hn = ha;
            auto mx = [](uint64_t & x, uint64_t v) { x ^= v + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2); x *= 1099511628211ull; };
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * n = cgraph->nodes[i];
                mx(ha, (uint64_t) n->op); mx(ha, (uint64_t) n->type);
                for (int d = 0; d < GGML_MAX_DIMS; ++d) mx(ha, (uint64_t) n->ne[d]);
                for (const char * c = n->name; *c; ++c) mx(hn, (uint64_t) (unsigned char) *c);
                mx(hd, (uint64_t) (uintptr_t) n->data);
                for (int j = 0; j < GGML_MAX_SRC; ++j) mx(hs, n->src[j] ? (uint64_t) (uintptr_t) n->src[j]->data : 0);
            }
            fprintf(stderr, "lc-gkey uid %llu n %d n0 %s ops %016llx names %016llx data %016llx srcs %016llx\n", (unsigned long long) cgraph->uid,
                cgraph->n_nodes, cgraph->nodes[0]->name, (unsigned long long) ha, (unsigned long long) hn, (unsigned long long) hd, (unsigned long long) hs);
        }
        if (cgraph->uid != 0) {
            if (memo.size() > 65536) memo.clear();
            memo.emplace(cgraph->uid, k);
        }
        return (const void *) k;
    }
    if (!by_shape) {
        return cgraph->nodes[0];
    }
    const ggml_tensor * last = cgraph->nodes[cgraph->n_nodes - 1];
    uintptr_t k = (uintptr_t) cgraph->nodes[0];
    k ^= ((uintptr_t) cgraph->n_nodes << 40) ^ ((uintptr_t) (last->ne[1] & 0xffff) << 24) ^ ((uintptr_t) (cgraph->nodes[0]->ne[1] & 0xffff) << 8);
    return (const void *) k;
}

static char lc_gcap_reason[256];
static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;
    lc_gcap_reason[0] = 0;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        snprintf(lc_gcap_reason, sizeof(lc_gcap_reason), "size %d->%d", (int) graph->node_props.size(), cgraph->n_nodes);
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));
        {
            // GGML_CUDA_GRAPH_KEY_STRUCT: a rebuilt graph has new ggml_tensor structs; compare what the captured kernels use
            // (data, shapes, strides, op params, the sources' data/shapes/strides), not the struct pointers
            static const bool by_struct = getenv("GGML_CUDA_GRAPH_KEY_STRUCT") != nullptr && atoi(getenv("GGML_CUDA_GRAPH_KEY_STRUCT")) != 0;
            if (by_struct) {
                for (int j = 0; j < GGML_MAX_SRC; ++j) prop.node.src[j] = nullptr;
                prop.node.view_src = nullptr;
            }
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            // LC_GRAPH_DIFF=N: print the first N mismatches (first differing node and field) of a known-size graph
            static int lc_diff_left = getenv("LC_GRAPH_DIFF") ? atoi(getenv("LC_GRAPH_DIFF")) : 0;
            if (!res) {
                const ggml_cuda_graph::node_properties & o = graph->node_props[i];
                const ggml_tensor * t = cgraph->nodes[i];
                const char * what = "other-field";
                int js = -1;
                if (o.node.data != t->data) what = "data";
                else if (memcmp(o.node.ne, t->ne, sizeof(t->ne))) what = "ne";
                else if (memcmp(o.node.nb, t->nb, sizeof(t->nb))) what = "nb";
                else if (memcmp(o.node.op_params, t->op_params, sizeof(t->op_params))) what = "op_params";
                else if (o.node.view_src != t->view_src || o.node.view_offs != t->view_offs) what = "view";
                else {
                    for (int j = 0; j < GGML_MAX_SRC; ++j) {
                        if (o.node_src_data_ptrs[j] != prop.node_src_data_ptrs[j]) { what = "src-data"; js = j; break; }
                        if (memcmp(o.node_src_ne[j], prop.node_src_ne[j], sizeof(prop.node_src_ne[j]))) { what = "src-ne"; js = j; break; }
                        if (memcmp(o.node_src_nb[j], prop.node_src_nb[j], sizeof(prop.node_src_nb[j]))) { what = "src-nb"; js = j; break; }
                        if (o.node.src[j] != t->src[j]) { what = "src-tensor"; js = j; break; }
                    }
                }
                snprintf(lc_gcap_reason, sizeof(lc_gcap_reason), "node %d %s %s diff %s src %d", i, ggml_op_desc(t), t->name, what, js);
                if (lc_diff_left > 0) { lc_diff_left--;
                fprintf(stderr, "lc-gdiff n_nodes %d node %d %s %s [%lld,%lld,%lld,%lld] diff %s src %d %s n0 %s\n",
                    cgraph->n_nodes, i, ggml_op_desc(t), t->name, (long long) t->ne[0], (long long) t->ne[1],
                    (long long) t->ne[2], (long long) t->ne[3], what, js, js >= 0 && t->src[js] ? t->src[js]->name : "-",
                    cgraph->nodes[0]->name); }
            }
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static void ggml_cuda_graph_instantiate(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph * graph, cudaGraphExec_t & instance, cudaGraph_t cuda_graph) {
    cudaError_t err = cudaGraphInstantiate(&instance, cuda_graph, nullptr, nullptr, 0);
    if (err == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream())); // the capture has ended: let launched graphs finish before freeing them
        size_t n_freed = 0;
        for (auto it = cuda_ctx->cuda_graphs.begin(); it != cuda_ctx->cuda_graphs.end(); ) {
            if (it->second.get() != graph && !it->second->instances.empty()) {
                n_freed++;
                it = cuda_ctx->cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("%s: out of device memory for a CUDA graph, freed %zu other graphs and retrying (a larger --moe-cache-margin-mib avoids this)\n", __func__, n_freed);
        }
        err = cudaGraphInstantiate(&instance, cuda_graph, nullptr, nullptr, 0);
    }
    CUDA_CHECK(err);
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph * graph, ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        ggml_cuda_graph_instantiate(cuda_ctx, graph, instance.handle, cuda_graph);
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        ggml_cuda_graph_instantiate(cuda_ctx, graph, instance.handle, cuda_graph);
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (idx < graph->instances.size()) {
        ggml_cuda_graph_update_executable(cuda_ctx, graph, graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        ggml_cuda_graph_instantiate(cuda_ctx, graph, graph->instances[idx].handle, cuda_graph);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
}
#endif // USE_CUDA_GRAPH

// GGML_CUDA_L2_WARM=<MiB> (0 = off, -1 = 85% of the L2 cache; AMD: MiB only): the matmul weights between this HOST_ADD and the next doorbell,
// in graph order, as far as they fit
static void ggml_cuda_l2_warm_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ctx.l2_warm.n = 0;
#if !defined(GGML_USE_MUSA)
    static const int64_t env = getenv("GGML_CUDA_L2_WARM") ? atoll(getenv("GGML_CUDA_L2_WARM")) : 0;
    if (env == 0 || (!GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[ctx.device].cc) && ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_VOLTA)) {
        return;
    }
    int l2 = 0;
#if defined(GGML_USE_HIP)
    l2 = 0; // the L2 is small, the Infinity Cache behind it holds the weights and HIP does not report its size: a budget in MiB is needed
#else
    CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, ctx.device));
#endif
    size_t left = env < 0 ? (size_t) l2/100*85 : (size_t) env << 20;
    for (int k = i + 1; k < cgraph->n_nodes && ctx.l2_warm.n < 16; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_MOE_DOORBELL || t->op == GGML_OP_HOST_ADD) {
            break;
        }
        if (t->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const ggml_tensor * w = t->src[0];
        const ggml_backend_buffer_t buf = w->view_src ? w->view_src->buffer : w->buffer;
        if (w->op != GGML_OP_NONE || w->ne[2] != 1 || w->ne[3] != 1 || buf == nullptr || !ggml_is_contiguous(w) ||
                ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !ggml_backend_buffer_is_cuda(buf) ||
                ((ggml_backend_cuda_buffer_context *) buf->context)->device != ctx.device) {
            continue;
        }
        const uintptr_t p = ((uintptr_t) w->data + 15) & ~(uintptr_t) 15;
        size_t          n = (((uintptr_t) w->data + ggml_nbytes(w)) - p)/16;
        bool dup = false;
        for (int r = 0; r < ctx.l2_warm.n; ++r) {
            dup = dup || ctx.l2_warm.p[r] == (const void *) p;
        }
        if (dup) {
            continue;
        }
        n = std::min(n, left/16); // the last one in part: its kernel reads the front rows first
        if (n*16 < (1u << 20)/4 && ggml_nbytes(w) > left) {
            break;
        }
        left -= n*16;
        ctx.l2_warm.p[ctx.l2_warm.n]   = (const void *) p;
        ctx.l2_warm.n16[ctx.l2_warm.n] = n;
        ctx.l2_warm.n++;
    }
    static int said = 0;
    if (said < 4 && ctx.l2_warm.n > 0) {
        ++said;
        size_t sum = 0;
        for (int r = 0; r < ctx.l2_warm.n; ++r) { sum += ctx.l2_warm.n16[r]*16; }
        fprintf(stderr, "ggml_cuda_l2_warm: %d weights, %.1f MB (L2 %d MiB)\n", ctx.l2_warm.n, sum/1e6, l2 >> 20);
    }
#else
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
#endif
}

// tandem.cpp: a GET_ROWS whose only use, through one reshape, is the K of a LIGHTNING_INDEXER a few nodes later (qwen4exp
// QSA gathers every pooled key of the context from the idx cache each token: ~8 MB and 35 us per attention layer at 32k on
// a 5060 Ti) is not run; the indexer reads the rows in place through the ids (lightning-indexer.cu), same values.
// Only for the vector kernel (4 heads, < 8 tokens, one stream). GGML_CUDA_LI_GATHER=0 turns it off.
static bool ggml_cuda_li_gather_defer(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_LI_GATHER") == nullptr || atoi(getenv("GGML_CUDA_LI_GATHER")) != 0;
    const ggml_tensor * gr = cgraph->nodes[i];
    if (!enabled || gr->op != GGML_OP_GET_ROWS) {
        return false;
    }
    const ggml_tensor * src = gr->src[0];
    const ggml_tensor * ids = gr->src[1];
    if (ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ggml_nrows(ids) != 1 || gr->type != GGML_TYPE_F32 ||
        src->ne[0] != 128 || src->ne[2] != 1 || src->ne[3] != 1 || src->nb[0] != ggml_type_size(src->type) ||
        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1) {
        return false;
    }
    switch (src->type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
            if (src->nb[1] % 16 != 0 || ((uintptr_t) src->data) % 16 != 0) {
                return false;
            }
            break;
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q4_0:
            break;
        default:
            return false;
    }
    const ggml_tensor * base = src;
    while (base->view_src) {
        base = base->view_src;
    }
    // the allocator may give the ids' memory (an input's too) to any node after the GET_ROWS, their last use: the deferred read would take that
    // node's values as row numbers (2026-12-28: illegal memory access after a 22k prompt, RTX 3060 Ti; elsewhere wrong rows without an error)
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    int jr = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (!ggml_cuda_is_view_or_noop(n) && (overlaps(n, ids) || overlaps(n, src))) {
            static bool said = false;
            if (!said) {
                said = true;
                GGML_LOG_INFO("%s: %s reuses the memory of the row numbers of %s: gathered as usual\n", __func__, n->name, gr->name);
            }
            return false;
        }
        if (jr < 0 && n->op == GGML_OP_RESHAPE && n->src[0] == gr) {
            if (ggml_node_get_use_count(cgraph, j) != 1 || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return false;
            }
            jr = j;
            continue;
        }
        if (jr >= 0 && n->op == GGML_OP_LIGHTNING_INDEXER && n->src[1] == cgraph->nodes[jr]) {
            const ggml_tensor * q = n->src[0];
            if (q->ne[0] != 128 || q->ne[1] != 4 || q->ne[2] >= 8 || q->ne[3] != 1 || n->src[1]->ne[2] != ids->ne[0] ||
                (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                return false;
            }
            ctx.li_dst = n;
            ctx.li_src = src;
            ctx.li_ids = ids;
            return true;
        }
        if (n->src[0] == gr || n->src[1] == gr) {
            return false;   // another use (use counts should rule this out)
        }
        // nothing in between may write the gathered memory
        if (!ggml_cuda_is_view_or_noop(n)) {
            const ggml_tensor * b = n;
            while (b->view_src) {
                b = b->view_src;
            }
            if (b == base) {
                return false;
            }
        }
    }
    return false;
}

// GGML_CUDA_HC_PROMPT_CHECK=1 (debug, slow): runs a prompt fusion starting at node i (hc-prompt.cu), then the separate kernels over the same nodes from the
// same inputs, and compares every output bit by bit. Returns the nodes to skip after i, 0: no fusion here
static int ggml_cuda_prompt_fuse_check(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    const bool post = node->op == GGML_OP_DSV4_HC_POST;
    if (!(post || node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_CONT) || ggml_nelements(node) < 64*1024) {
        return 0;
    }
    // the inputs from outside the run, which the run may overwrite
    std::vector<std::pair<const ggml_tensor *, std::vector<char>>> in;
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    for (int k = i; k < std::min(cgraph->n_nodes, i + 16); ++k) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * t = cgraph->nodes[k]->src[s];
            if (t == nullptr || ggml_nbytes(t) == 0 || (t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) { continue; }
            const ggml_tensor * b = t->view_src ? t->view_src : t;
            bool inside = false;
            for (int q = i; q < k; ++q) { inside = inside || cgraph->nodes[q] == b; }
            for (auto & e : in) { inside = inside || e.first == b; }
            if (inside || !ggml_backend_buffer_is_cuda(b->buffer)) { continue; }
            in.emplace_back(b, std::vector<char>(ggml_nbytes(b)));
            CUDA_CHECK(cudaMemcpy(in.back().second.data(), b->data, ggml_nbytes(b), cudaMemcpyDeviceToHost));
        }
    }
    int n = ggml_cuda_hc_mix_fuse(ctx, cgraph, i);
    if (n == 0) { n = ggml_cuda_gcp_fuse(ctx, cgraph, i); }
    if (n <= 0) {
        return 0;
    }
    std::vector<std::vector<uint32_t>> got;
    std::vector<ggml_tensor *> out;
    const bool mix = post || cgraph->nodes[i + n]->op == GGML_OP_DSV4_HC_PRE;
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    for (int k = i; k <= i + n; ++k) {
        ggml_tensor * o = cgraph->nodes[k];
        if (mix ? (o->op == GGML_OP_DSV4_HC_POST || o->op == GGML_OP_DSV4_HC_PRE || o->op == GGML_OP_SCALE)
                : node->op == GGML_OP_CONT ? (o->op == GGML_OP_UNARY || o->op == GGML_OP_SCALE) : k == i + n) {
            out.push_back(o);
            got.emplace_back(ggml_nelements(o));
            CUDA_CHECK(cudaMemcpy(got.back().data(), o->data, ggml_nbytes(o), cudaMemcpyDeviceToHost));
        }
    }
    for (auto & e : in) {
        CUDA_CHECK(cudaMemcpy(e.first->data, e.second.data(), e.second.size(), cudaMemcpyHostToDevice));
    }
    static size_t n_run = 0, n_bad = 0;
    std::string msg;
    std::vector<std::vector<uint32_t>> ref(out.size());
    for (int k = i, c = 0; k <= i + n; ++k) {
        ggml_tensor * o = cgraph->nodes[k];
        ggml_cuda_compute_forward(ctx, o);
        if (c < (int) out.size() && out[c] == o) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            std::vector<uint32_t> r(ggml_nelements(o));
            CUDA_CHECK(cudaMemcpy(r.data(), o->data, ggml_nbytes(o), cudaMemcpyDeviceToHost));
            size_t bad = 0; double mx = 0, mr = 0;
            // not written by the fusions: the down rows of the scale, the q and k heads of the silu
            const int64_t lo = mix && o->op == GGML_OP_SCALE ? o->ne[0] - 4 : o->op == GGML_OP_UNARY ? o->ne[0]/2 : 0;
            for (size_t q = 0; q < r.size(); ++q) {
                if ((int64_t) (q % o->ne[0]) < lo) { continue; }
                const float fa = *(const float *) &r[q], fb = *(const float *) &got[c][q];
                bad += r[q] != got[c][q]; mx = std::max(mx, (double) fabsf(fa - fb)); mr = std::max(mr, (double) fabsf(fa));
            }
            n_bad += bad > 0;
            msg += std::string(" ") + ggml_op_name(o->op) + " " + std::to_string(bad) + "/" + std::to_string(r.size()) + " max " + std::to_string(mx) + " of " + std::to_string(mr);
            ++c;
        }
    }
    if (++n_run <= 12 || n_run % 100 == 0) {
        fprintf(stderr, "HCP_CHECK run %zu %s, outputs that differ so far %zu:%s\n", n_run, ggml_op_name(node->op), n_bad, msg.c_str());
    }
    return n;
}

// GGML_CUDA_FUSE_CHECK=1 (debug): after a fused range [i0, i1], its outputs (read after it) that share bytes with an input from before it. The allocator
// frees an input after its last reader in the unfused order, so a kernel that writes such an output while it still reads that input is wrong, unless it
// works in place or stages. Each kind of case is printed once
static void ggml_cuda_fuse_check(const ggml_cgraph * cgraph, int i0, int i1) {
    static std::set<std::string> said;
    auto root = [](const ggml_tensor * t) { while (t->view_src) t = t->view_src; return t; };
    std::unordered_set<const ggml_tensor *> made;
    for (int k = i0; k <= i1; ++k) { if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) made.insert(root(cgraph->nodes[k])); }
    std::unordered_set<const ggml_tensor *> later;
    for (int k = i1 + 1; k < std::min(cgraph->n_nodes, i1 + 400); ++k) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) { if (cgraph->nodes[k]->src[j]) later.insert(root(cgraph->nodes[k]->src[j])); }
    }
    for (int k = i0; k <= i1; ++k) {
        const ggml_tensor * o = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(o) || !o->data || (k != i1 && !later.count(root(o)))) continue;
        const char * a = (const char *) o->data, * ae = a + ggml_nbytes(o);
        for (int q = i0; q <= i1; ++q) {
            const ggml_tensor * t = cgraph->nodes[q];
            if (ggml_cuda_is_view_or_noop(t)) continue;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * r = t->src[j];
                if (!r || !r->data || made.count(root(r)) || root(r) == root(o)) continue;
                const char * b = (const char *) r->data, * be = b + ggml_nbytes(r);
                if (a >= be || b >= ae) continue;
                auto cut = [](const char * n) { const char * d = strrchr(n, '-'); return d ? std::string(n, d) : std::string(n, strncmp(n, "node_", 5) == 0 ? 4 : strlen(n)); };
                const std::string key = std::string(ggml_op_name(cgraph->nodes[i0]->op)) + ".." + ggml_op_name(cgraph->nodes[i1]->op) + " (" + std::to_string(i1 - i0 + 1) +
                    "): writes " + cut(o->name) + " " + ggml_op_name(o->op) + " +" + std::to_string(k - i0) + " over " + cut(r->name) + " " + ggml_op_name(r->op) + " src" + std::to_string(j) +
                    " of +" + std::to_string(q - i0) + " " + ggml_op_name(t->op) + (a == b ? " (same start)" : " (shifted)");
                if (said.insert(key).second) {
                    fprintf(stderr, "fuse_check: node %d %s: %s, %lld rows\n", i0, o->name, key.c_str(), (long long) ggml_nrows(o));
                }
            }
        }
    }
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    // GGML_CUDA_Q8_CACHE: q8_1 inputs are reused only within one evaluation
    cuda_ctx->q8_cache_epoch++;

    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);
            static int n_launch_said = 0;
            if (n_launch_said < 2) { n_launch_said++; fprintf(stderr, "ggml_cuda: launching %d streams at %s (capture %d)\n", concurrent_event->n_streams, node->name, (int) use_cuda_graph); }

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
                // llama-moe: say once when the runtime check drops the concurrent regions (writes of two branches overlap)
                static int n_said = 0;
                if (!should_launch_concurrent_events && n_said < 3) {
                    n_said++;
                    fprintf(stderr, "ggml_cuda: %zu concurrent regions dropped (branch writes overlap) in a graph of %d nodes\n",
                        stream_ctx.concurrent_events.size(), cgraph->n_nodes);
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            cuda_ctx->li_dst = nullptr;
            cuda_ctx->side_done.clear();
            static const bool fuse_check = getenv("GGML_CUDA_FUSE_CHECK") != nullptr && atoi(getenv("GGML_CUDA_FUSE_CHECK")) != 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && ggml_cuda_moe_db_open == 0) {
                    ggml_cuda_side_warm_join(*cuda_ctx);
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (!is_concurrent_event_active && should_launch_concurrent_events) {
                    // llama-moe regions (first_node set): fork right before the region's first node
                    for (auto & [fork_node, ev] : stream_ctx.concurrent_events) {
                        if (ev.first_node == node) {
                            try_launch_concurrent_event(fork_node);
                            break;
                        }
                    }
                }
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                if (fuse_check && i - prev_i > 1) {
                    ggml_cuda_fuse_check(cgraph, prev_i, i - 1);
                }
                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                if (node->view_src != nullptr) {
                    // a node writing through a view (in place) changes its base: drop q8_1 copies of that base
                    const ggml_tensor * vbase = node->view_src;
                    while (vbase->view_src) { vbase = vbase->view_src; }
                    for (auto & e : cuda_ctx->q8_cache) {
                        if (e.base == vbase) { e.epoch = 0; }
                    }
                }
                if (node->op == GGML_OP_HOST_ADD) {
                    ggml_cuda_l2_warm_plan(*cuda_ctx, cgraph, i);
                }
                if (ggml_cuda_li_gather_defer(*cuda_ctx, cgraph, i)) {
                    continue;
                }
                {
                    static const bool hcp_check = getenv("GGML_CUDA_HC_PROMPT_CHECK") && atoi(getenv("GGML_CUDA_HC_PROMPT_CHECK")) != 0;
                    if (hcp_check) {
                        const int n_done = ggml_cuda_prompt_fuse_check(*cuda_ctx, cgraph, i);
                        if (n_done > 0) {
                            i += n_done;
                            continue;
                        }
                    }
                    const int hc_skip = ggml_cuda_hc_mix_fuse(*cuda_ctx, cgraph, i);
                    if (hc_skip > 0) {
                        i += hc_skip;
                        continue;
                    }
                    const int gp_skip = ggml_cuda_gcp_fuse(*cuda_ctx, cgraph, i);
                    if (gp_skip != 0) {
                        i += std::max(0, gp_skip);
                        continue;
                    }
                    const int ia_skip = ggml_cuda_idx_all_fuse(*cuda_ctx, cgraph, i);
                    if (ia_skip > 0) {
                        i += ia_skip;
                        continue;
                    }
                    const int is_skip = ggml_cuda_idx_sel_fuse(*cuda_ctx, cgraph, i);
                    if (is_skip > 0) {
                        i += is_skip;
                        continue;
                    }
                    const int ik_skip = ggml_cuda_idx_key_fuse(*cuda_ctx, cgraph, i);
                    if (ik_skip > 0) {
                        i += ik_skip;
                        continue;
                    }
                    const int gm_skip = ggml_cuda_gdn_mid_fuse(*cuda_ctx, cgraph, i);
                    if (gm_skip != 0) {
                        i += std::max(0, gm_skip);
                        continue;
                    }
                    const int gc_skip = ggml_cuda_gdn_conv_fuse(*cuda_ctx, cgraph, i);
                    if (gc_skip > 0) {
                        i += gc_skip;
                        continue;
                    }
                    const int gc2_skip = ggml_cuda_gdn_conv2_fuse(*cuda_ctx, cgraph, i);
                    if (gc2_skip > 0) {
                        i += gc2_skip;
                        continue;
                    }
                    const int gg_skip = ggml_cuda_gdn_gates_fuse(*cuda_ctx, cgraph, i);
                    if (gg_skip > 0) {
                        i += gg_skip;
                        continue;
                    }
                    const int go_skip = ggml_cuda_gdn_out_fuse(*cuda_ctx, cgraph, i);
                    if (go_skip > 0) {
                        i += go_skip;
                        continue;
                    }
                    const int gn_skip = ggml_cuda_gated_norm_fuse(*cuda_ctx, cgraph, i);
                    if (gn_skip > 0) {
                        i += gn_skip;
                        continue;
                    }
                    const int nm_skip = ggml_cuda_norm_mul_q8_fuse(*cuda_ctx, cgraph, i);
                    if (nm_skip > 0) {
                        i += nm_skip;
                        continue;
                    }
                }
                int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                // GGML_CUDA_NAN_CHECK=1 (debug, with GGML_CUDA_DISABLE_GRAPHS=1): after each node, the first contiguous F32
                // result holding a NaN (not Inf: masks) is reported with its sources, then the process aborts
                // =2: Inf too, except the ops whose results are masked scores
                static const int nan_check = getenv("GGML_CUDA_NAN_CHECK") ? atoi(getenv("GGML_CUDA_NAN_CHECK")) : 0;
                if (nan_check > 0 && !use_cuda_graph && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
                    const bool chk_inf = nan_check >= 2 && node->op != GGML_OP_LIGHTNING_INDEXER && node->op != GGML_OP_FILL &&
                        node->op != GGML_OP_SOFT_MAX && node->op != GGML_OP_SET_ROWS && node->op != GGML_OP_CPY;
                    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                    std::vector<float> h(ggml_nelements(node));
                    CUDA_CHECK(cudaMemcpy(h.data(), node->data, ggml_nbytes(node), cudaMemcpyDeviceToHost));
                    int64_t bad = -1;
                    for (int64_t k = 0; k < (int64_t) h.size() && bad < 0; ++k) {
                        if (std::isnan(h[k]) || (chk_inf && std::isinf(h[k]))) {
                            bad = k;
                        }
                    }
                    if (bad >= 0) {
                        GGML_LOG_ERROR("NAN_CHECK: node %d %s (%s) [%lld,%lld,%lld,%lld] element %lld = %f\n", i, node->name,
                            ggml_op_desc(node), (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2],
                            (long long) node->ne[3], (long long) bad, h[bad]);
                        for (int j = 0; j < GGML_MAX_SRC; j++) {
                            const ggml_tensor * s = node->src[j];
                            if (s) {
                                // NaN count of a contiguous F32 source (device or host memory), then its view chain to the op
                                int64_t n_nan = -1;
                                if (s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && s->data) {
                                    std::vector<float> hs(ggml_nelements(s));
                                    if (cudaMemcpy(hs.data(), s->data, ggml_nbytes(s), cudaMemcpyDefault) == cudaSuccess) {
                                        n_nan = 0;
                                        for (float v : hs) {
                                            n_nan += !std::isfinite(v) ? 1 : 0;
                                        }
                                    } else {
                                        (void) cudaGetLastError();
                                    }
                                }
                                GGML_LOG_ERROR("NAN_CHECK:   src%d %s (%s) %s [%lld,%lld,%lld,%lld] nonfinite=%lld buf=%s\n", j, s->name, ggml_op_desc(s),
                                    ggml_type_name(s->type), (long long) s->ne[0], (long long) s->ne[1], (long long) s->ne[2], (long long) s->ne[3],
                                    (long long) n_nan, s->buffer ? ggml_backend_buffer_name(s->buffer) : "-");
                                for (const ggml_tensor * v = s; v->view_src || (v->op == GGML_OP_RESHAPE && v->src[0]); ) {
                                    v = v->view_src ? v->view_src : v->src[0];
                                    GGML_LOG_ERROR("NAN_CHECK:     <- %s (%s) src0 %s src1 %s src2 %s\n", v->name, ggml_op_desc(v),
                                        v->src[0] ? v->src[0]->name : "-", v->src[1] ? v->src[1]->name : "-", v->src[2] ? v->src[2]->name : "-");
                                }
                            }
                        }
                        GGML_ABORT("NAN_CHECK");
                    }
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

        if (cuda_ctx->side_open) {
            ggml_cuda_side_warm_join(*cuda_ctx); // a capture must not end with an open fork
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// tandem.cpp VQ2: upload the codebook (ggml_vq2_set_table) to every translation unit that decodes VQ2, once per device and
// table version; here, before any graph capture of this compute
static void ggml_cuda_vq2_sync(int device) {
    static int ver[GGML_CUDA_MAX_DEVICES] = {0};
    const int v = ggml_vq2_table_version();
    if (v == ver[device]) {
        return;
    }
    const float * tab = ggml_vq2_table();
    std::vector<half> h(512*8);
    for (int i = 0; i < 512*8; ++i) {
        h[i] = __float2half(tab[i]);
    }
    ggml_cuda_set_device(device);
    ggml_cuda_vq2_upload_convert(h.data());
    ggml_cuda_vq2_upload_mmvq(h.data());
    ggml_cuda_vq2_upload_mm(h.data());
    ver[device] = v;
}

// GGML_CUDA_GATED_NORM_FUSE=1 (qwen4exp GDN decode, one token): at the output gate, the run
//   SIGMOID(z heads) -> MUL(normed, gate) -> [reshape] -> MUL_MAT out (quantized, one column)
// as one kernel: sigmoid(z)*normed as the fused unary-gated kernel computes it, written out and also quantized to q8_1 into
// the q8 cache (GGML_CUDA_Q8_CACHE), where the out matmul finds it instead of quantizing (quantize_q8_1's arithmetic: the
// same bits). The norm and the z matmul before it run as before, in graph order: running z earlier is unsafe, the
// allocator may place z over the norm's input (its last reader is the norm). Returns the nodes to skip (to the MUL).
static __global__ void gated_out_fused(const float * __restrict__ z, const int64_t sz, const float * __restrict__ g, const int64_t sg,
        float * __restrict__ out, block_q8_1 * __restrict__ q8, const int ne0, const int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;   // n % QK8_1 == 0 and blockDim % 32 == 0: whole warps per q8_1 block
    if (i >= n) return;
    const int r = i / ne0, c = i % ne0;
    const float o = (1.0f / (1.0f + expf(-z[r*sz + c]))) * g[r*sg + c];   // op_sigmoid (unary.cu) times the gate input
    out[i] = o;
    if (q8 != nullptr) {
        const int ib = i / QK8_1, iqs = i % QK8_1;
        float amax = fabsf(o);
        amax = warp_reduce_max<QK8_1>(amax);
        const float d = amax / 127.0f;
        const float q = amax == 0.0f ? 0.0f : roundf(o / d);
        q8[ib].qs[iqs] = q;
        // ds.y = d * sum(q), quantize_q8_1's current meaning (up quantize.cu; read by the q4_1/q5_1/iq1_s vec dots)
        const int sum = warp_reduce_sum<QK8_1, true>((int) q);
        if (iqs == 0) { q8[ib].ds = make_half2(d, d * sum); }
    }
}

static bool gnf_view(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || ggml_is_empty(t) || t->op == GGML_OP_NONE;
}
static const ggml_tensor * gnf_base(const ggml_tensor * t) { while (t->view_src) { t = t->view_src; } return t; }
static int ggml_cuda_gated_norm_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_GATED_NORM_FUSE") != nullptr && atoi(getenv("GGML_CUDA_GATED_NORM_FUSE")) != 0;
    const ggml_tensor * sg = cgraph->nodes[i];
    if (!enabled || sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID) return 0;
    const int n = cgraph->n_nodes;
    const ggml_tensor * z = sg->src[0];
    if (z->type != GGML_TYPE_F32 || sg->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float) || z->ne[2] != 1 || z->ne[3] != 1 || !ggml_is_contiguous(sg)) return 0;
    int j = i + 1;
    auto next = [&]() -> ggml_tensor * { while (j < n && gnf_view(cgraph->nodes[j])) ++j; return j < n ? cgraph->nodes[j++] : nullptr; };
    ggml_tensor * m2 = next();
    if (!m2 || m2->op != GGML_OP_MUL || !ggml_is_contiguous(m2) || m2->type != GGML_TYPE_F32) return 0;
    const ggml_tensor * g = m2->src[0] == sg ? m2->src[1] : (m2->src[1] == sg ? m2->src[0] : nullptr);
    if (!g || g->type != GGML_TYPE_F32 || g->nb[0] != sizeof(float) || !ggml_are_same_shape(g, sg) || g->ne[2] != 1) return 0;
    const int last = j - 1;
    const int ne0 = (int) sg->ne[0], nel = (int) ggml_nelements(sg);
    if (nel % QK8_1 != 0) return 0;
    ggml_tensor * om = next();
    const bool q8_on = getenv("GGML_CUDA_Q8_CACHE") != nullptr && atoi(getenv("GGML_CUDA_Q8_CACHE")) != 0;
    const bool feed = q8_on && om && om->op == GGML_OP_MUL_MAT && gnf_base(om->src[1]) == m2 && om->src[1]->data == m2->data &&
            ggml_is_quantized(om->src[0]->type) && om->src[1]->ne[1] == 1 && om->src[1]->ne[0] == nel &&
            nel % MATRIX_ROW_PADDING == 0 && (size_t) (nel/QK8_1)*sizeof(block_q8_1) <= GGML_CUDA_Q8_CACHE_SIZE;
    if (!feed) return 0;   // without the q8_1 copy there is nothing to win over the fused unary-gated kernel
    if (ctx.read_after(cgraph, last, sg)) return 0;
    // elementwise: out may coincide with an input exactly (same layout) but must not partly overlap one
    auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * pa = (const char *) a->data, * pb = (const char *) b->data;
        return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
    };
    auto same = [&](const ggml_tensor * a) { return a->data == m2->data && a->nb[1] == m2->nb[1]; };
    if ((ov(m2, z) && !same(z)) || (ov(m2, g) && !same(g))) return 0;
    if (ctx.q8_cache_mem == nullptr) {
        CUDA_CHECK(cudaMalloc(&ctx.q8_cache_mem, GGML_CUDA_Q8_CACHE_N*GGML_CUDA_Q8_CACHE_SIZE));
    }
    const int slot = ctx.q8_cache_next;
    ctx.q8_cache_next = (ctx.q8_cache_next + 1) % GGML_CUDA_Q8_CACHE_N;
    ggml_cuda_q8_cache_entry & e = ctx.q8_cache[slot];
    const ggml_tensor * src1 = om->src[1];
    e.base = gnf_base(src1); e.data = src1->data; e.epoch = ctx.q8_cache_epoch;
    memcpy(e.ne, src1->ne, sizeof(e.ne)); memcpy(e.nb, src1->nb, sizeof(e.nb));
    block_q8_1 * q8 = (block_q8_1 *) (ctx.q8_cache_mem + slot*GGML_CUDA_Q8_CACHE_SIZE);
    gated_out_fused<<<(nel + 255)/256, 256, 0, ctx.stream()>>>((const float *) z->data, z->nb[1]/sizeof(float), (const float *) g->data,
        g->nb[1]/sizeof(float), (float *) m2->data, q8, ne0, nel);
    CUDA_CHECK(cudaGetLastError());
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "ggml_cuda_gated_norm_fuse: fused %d nodes (%d values, q8_1 into the cache)\n", last - i + 1, nel); }
    return last - i;
}

// GGML_CUDA_NORM_MUL_Q8_FUSE=1 (qwen4exp decode): the chain
//   RMS_NORM -> MUL(norm weight) -> [views] -> MUL_MAT(quantized, MMVQ, at most MMVQ_MAX_BATCH_SIZE columns)
// as one kernel: the fused norm+mul arithmetic of upstream's rms_norm kernel (norm.cu: rms_norm_f32 with do_multiply),
// plus the post-mul values quantized to q8_1 into the q8 cache with quantize_q8_1's arithmetic, where the matvec finds
// them instead of launching its own quantize. The unfused path is fusion.cu's RMS_NORM+MUL plus quantize_q8_1 in
// mmvq.cu; both write exactly the bits this kernel writes. Returns the nodes to skip (to the MUL).
static __device__ __forceinline__ float nmq_max8(float x) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        x = fmaxf(x, ggml_cuda_shfl_xor(x, off, 8));
    }
    return x;
}
static __device__ __forceinline__ int nmq_sum8(int x) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        x += ggml_cuda_shfl_xor(x, off, 8);
    }
    return x;
}

// BLOCK matches rms_norm_f32's vec dispatch for ncols/4 <= 1024 (vpt 1); the norm arithmetic is copied from that
// kernel expression by expression, so the same compile flags give the same floating-point operations.
template <int BLOCK>
static __global__ void norm_mul_q8_f32(const float * __restrict__ x, float * __restrict__ dst, block_q8_1 * __restrict__ q8,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t sx1, const int64_t sx2, const int64_t sx3, const float eps,
        const float * __restrict__ mul, const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const uint3 mnc, const uint3 mnr, const uint3 mch, const uint3 msa) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4  = ncols / 4;

    extern __shared__ float s_sum[];

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*sx3 + channel*sx2 + row*sx1;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;
            const float * mulc = mul + fastmodulo(sample, msa)*sm3 + fastmodulo(channel, mch)*sm2 + fastmodulo(row, mnr)*sm1;

            float4 xs  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float  tmp = 0.0f;
            const int i = tid;
            if (i < n4) {
                xs  = ((const float4 *) xc)[i];
                tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            }
            tmp = block_reduce<block_reduce_method::SUM, BLOCK>(tmp, s_sum);
            const float scale = rsqrtf(tmp / ncols + eps);

            if (i < n4) {
                const float4 m = ((const float4 *) mulc)[i];
                float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
                r.x *= m.x;
                r.y *= m.y;
                r.z *= m.z;
                r.w *= m.w;
                ((float4 *) dstc)[i] = r;

                // q8_1 of the values just written, as quantize_q8_1 computes it: ncols % 128 == 0 makes the 8 threads
                // (32 values) of a block whole lanes of one warp, and keeps the index arithmetic inside the row
                block_q8_1 * y = q8 + (((int64_t) sample*nchannels + channel)*nrows + row)*(ncols/QK8_1) + i/8;
                const int iqs = 4*(i % 8);
                float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
                amax = nmq_max8(amax);
                const float  d  = amax / 127.0f;
                const int8_t q0 = amax == 0.0f ? 0 : roundf(r.x / d);
                const int8_t q1 = amax == 0.0f ? 0 : roundf(r.y / d);
                const int8_t q2 = amax == 0.0f ? 0 : roundf(r.z / d);
                const int8_t q3 = amax == 0.0f ? 0 : roundf(r.w / d);
                y->qs[iqs + 0] = q0;
                y->qs[iqs + 1] = q1;
                y->qs[iqs + 2] = q2;
                y->qs[iqs + 3] = q3;
                const int sum = nmq_sum8((int) q0 + (int) q1 + (int) q2 + (int) q3);
                if (iqs == 0) {
                    y->ds = make_half2(d, d * sum);
                }
            }
            __syncthreads(); // s_sum is reused by the next channel/sample; the values above are complete
        }
    }
}

static int ggml_cuda_norm_mul_q8_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_NORM_MUL_Q8_FUSE") != nullptr && atoi(getenv("GGML_CUDA_NORM_MUL_Q8_FUSE")) != 0;
    static const bool q8_cache = getenv("GGML_CUDA_Q8_CACHE") != nullptr && atoi(getenv("GGML_CUDA_Q8_CACHE")) != 0;
    if (!enabled || !q8_cache) return 0;
    const ggml_tensor * rn = cgraph->nodes[i];
    if (rn->op != GGML_OP_RMS_NORM || rn->src[0] == nullptr) return 0;
    const ggml_tensor * x = rn->src[0];
    const int ncols = (int) x->ne[0];
    const int n4    = ncols / 4;
    // the vec path with vpt 1, whole warps per row and a block size up to 1024 (the same launch as rms_norm_f32)
    if (x->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) return 0;
    if (ncols <= 0 || ncols % 128 != 0 || n4 > 1024 || !ggml_cuda_is_aligned(x, 16)) return 0;
    float eps = 0.0f;
    memcpy(&eps, rn->op_params, sizeof(float));
    if (eps < 0.0f) return 0;

    int j = i + 1;
    auto next = [&]() -> ggml_tensor * { while (j < cgraph->n_nodes && gnf_view(cgraph->nodes[j])) ++j; return j < cgraph->n_nodes ? cgraph->nodes[j++] : nullptr; };
    ggml_tensor * m = next();
    if (!m || m->op != GGML_OP_MUL || m->type != GGML_TYPE_F32 || m->nb[0] != sizeof(float) || !ggml_is_contiguous(m)) return 0;
    if (m->src[0] != rn && m->src[1] != rn) return 0;
    const ggml_tensor * w = m->src[0] == rn ? m->src[1] : m->src[0];
    if (w == nullptr || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) || w->ne[0] != ncols ||
            !ggml_is_contiguous(w) || !ggml_cuda_is_aligned(w, 16)) return 0;
    if (!ggml_are_same_shape(m, rn) || !ggml_are_same_shape(rn, x) || !ggml_cuda_is_aligned(m, 16)) return 0;
    const int last = j - 1;
    if (ctx.read_after(cgraph, last, rn)) return 0;   // the norm's own output is not written here

    ggml_tensor * om = next();
    if (!om || om->op != GGML_OP_MUL_MAT || om->src[0] == nullptr || om->src[1] == nullptr || om->type != GGML_TYPE_F32) return 0;
    const ggml_tensor * s0 = om->src[0];
    const ggml_tensor * s1 = om->src[1];
    if (!ggml_is_quantized(s0->type) || s1->type != GGML_TYPE_F32) return 0;
    // the matvec reads the mul's bytes (a reshape/view of the whole tensor: same data, extent and flat order)
    if (s1->data != m->data || ggml_nbytes(s1) != ggml_nbytes(m) || !ggml_is_contiguous(s1) || s1->nb[0] != sizeof(float)) return 0;
    if (s1->ne[2] != 1 || s1->ne[3] != 1 || s1->ne[1] > MMVQ_MAX_BATCH_SIZE) return 0;
    if (s1->ne[0] % MATRIX_ROW_PADDING != 0) return 0;   // no q8_1 row padding, see ne10_padded in mmvq.cu
    if ((size_t) (s1->ne[1]*(s1->ne[0]/QK8_1))*sizeof(block_q8_1) > GGML_CUDA_Q8_CACHE_SIZE) return 0;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // only claim the chain when the matmul really takes MMVQ and really reads the q8 cache
    if (ggml_cuda_should_use_mmq_few(s0, s1, nullptr, om, cc)) return 0;
    if (!ggml_cuda_should_use_mmvq(s0->type, cc, s1->ne[1])) return 0;

    // the output may coincide with an input exactly (same layout) but must not partly overlap one
    auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * pa = (const char *) a->data, * pb = (const char *) b->data;
        return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
    };
    auto same = [&](const ggml_tensor * a) { return a->data == m->data && a->nb[1] == m->nb[1]; };
    if ((ov(m, x) && !same(x)) || (ov(m, w) && !same(w))) return 0;

    if (ctx.q8_cache_mem == nullptr) {
        CUDA_CHECK(cudaMalloc(&ctx.q8_cache_mem, GGML_CUDA_Q8_CACHE_N*GGML_CUDA_Q8_CACHE_SIZE));
    }
    const int slot = ctx.q8_cache_next;
    ctx.q8_cache_next = (ctx.q8_cache_next + 1) % GGML_CUDA_Q8_CACHE_N;
    ggml_cuda_q8_cache_entry & e = ctx.q8_cache[slot];
    e.base = gnf_base(s1); e.data = s1->data; e.epoch = ctx.q8_cache_epoch;
    memcpy(e.ne, s1->ne, sizeof(e.ne)); memcpy(e.nb, s1->nb, sizeof(e.nb));
    block_q8_1 * q8 = (block_q8_1 *) (ctx.q8_cache_mem + slot*GGML_CUDA_Q8_CACHE_SIZE);

    const dim3 blocks_num((unsigned) x->ne[1], (unsigned) MIN(x->ne[2], (int64_t) UINT16_MAX), (unsigned) MIN(x->ne[3], (int64_t) UINT16_MAX));
    const float * xp = (const float *) x->data;
    float       * dp = (float *) m->data;
    const float * mp = (const float *) w->data;
    const int64_t sm1 = w->nb[1]/sizeof(float), sm2 = w->nb[2]/sizeof(float), sm3 = w->nb[3]/sizeof(float);
    const uint3 mnc = init_fastdiv_values((uint64_t) w->ne[0]);
    const uint3 mnr = init_fastdiv_values((uint64_t) w->ne[1]);
    const uint3 mch = init_fastdiv_values((uint64_t) w->ne[2]);
    const uint3 msa = init_fastdiv_values((uint64_t) w->ne[3]);
    const int64_t sx1 = x->nb[1]/sizeof(float), sx2 = x->nb[2]/sizeof(float), sx3 = x->nb[3]/sizeof(float);
    const int nrows = (int) x->ne[1], nchannels = (int) x->ne[2], nsamples = (int) x->ne[3];

#define NMQ_LAUNCH(BLOCK) \
    do { \
        norm_mul_q8_f32<BLOCK><<<blocks_num, dim3(BLOCK, 1, 1), BLOCK > WARP_SIZE ? 32*sizeof(float) : 0, ctx.stream()>>>( \
            xp, dp, q8, ncols, nrows, nchannels, nsamples, sx1, sx2, sx3, eps, mp, sm1, sm2, sm3, mnc, mnr, mch, msa); \
    } while (0)
    if      (n4 <= 32)  { NMQ_LAUNCH(32);   }
    else if (n4 <= 128) { NMQ_LAUNCH(128);  }
    else if (n4 <= 256) { NMQ_LAUNCH(256);  }
    else if (n4 <= 512) { NMQ_LAUNCH(512);  }
    else                { NMQ_LAUNCH(1024); }
#undef NMQ_LAUNCH
    CUDA_CHECK(cudaGetLastError());

    static bool said = false;
    if (!said) {
        said = true;
        fprintf(stderr, "ggml_cuda_norm_mul_q8_fuse: fused %d nodes (norm %d x %d, %d matvec columns, q8_1 into the cache)\n",
                last - i + 1, ncols, nrows, (int) s1->ne[1]);
    }
    return last - i;
}

// The GDN layer's output gate (qwen4exp, up to 8 tokens): RMS_NORM(x) -> MUL(norm weight) -> SIGMOID(z) -> MUL -> [reshape] -> MUL_MAT(out),
// up to the second MUL in one kernel, one warp per (head, token) with norm_mul_q8_f32's arithmetic; when the matmul takes MMVQ also
// the q8_1 blocks it reads (into the q8 cache). GGML_CUDA_GDN_MID_FUSE=0: off
static __global__ void gdn_out_fused(const float * x, const int64_t sx1, const int64_t sx2, const float * mul, const float * z, const int64_t sz1, const int64_t sz2,
        float * dst, block_q8_1 * q8, const int nrows, const float eps) {
    ggml_cuda_pdl_sync();
    const int row = blockIdx.x, tok = blockIdx.y, i = threadIdx.x;
    const float4 xs = ((const float4 *) (x + tok*sx2 + row*sx1))[i];
    float tmp = 0.0f;
    tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { tmp += ggml_cuda_shfl_xor(tmp, o, 32); }
    const float scale = rsqrtf(tmp / 128 + eps);
    const float4 m = ((const float4 *) mul)[i];
    const float4 g = ((const float4 *) (z + tok*sz2 + row*sz1))[i];
    float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
    r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
    r.x *= 1.0f / (1.0f + expf(-g.x));
    r.y *= 1.0f / (1.0f + expf(-g.y));
    r.z *= 1.0f / (1.0f + expf(-g.z));
    r.w *= 1.0f / (1.0f + expf(-g.w));
    const int64_t at = (int64_t) (tok*nrows + row);
    ((float4 *) (dst + at*128))[i] = r;
    if (q8 != nullptr) {
        block_q8_1 * y = q8 + at*4 + i/8;
        const int iqs = 4*(i % 8);
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = nmq_max8(amax);
        const float  d  = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : roundf(r.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : roundf(r.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : roundf(r.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : roundf(r.w / d);
        y->qs[iqs + 0] = q0;
        y->qs[iqs + 1] = q1;
        y->qs[iqs + 2] = q2;
        y->qs[iqs + 3] = q3;
        const int sum = nmq_sum8((int) q0 + (int) q1 + (int) q2 + (int) q3);
        if (iqs == 0) {
            y->ds = make_half2(d, d * sum);
        }
    }
}

static int ggml_cuda_gdn_out_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled  = getenv("GGML_CUDA_GDN_MID_FUSE") == nullptr || atoi(getenv("GGML_CUDA_GDN_MID_FUSE")) != 0;
    static const bool q8_cache = getenv("GGML_CUDA_Q8_CACHE") != nullptr && atoi(getenv("GGML_CUDA_Q8_CACHE")) != 0;
    const ggml_tensor * rn = cgraph->nodes[i];
    if (!enabled || rn->op != GGML_OP_RMS_NORM) return 0;
    const ggml_tensor * x = rn->src[0];
    if (x->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 || x->ne[0] != 128 || x->ne[2] > 8 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || !ggml_cuda_is_aligned(x, 16)) return 0;
    int j = i + 1;
    auto next = [&]() -> ggml_tensor * { while (j < cgraph->n_nodes && gnf_view(cgraph->nodes[j])) ++j; return j < cgraph->n_nodes ? cgraph->nodes[j++] : nullptr; };
    const ggml_tensor * m1 = next();
    if (!m1 || m1->op != GGML_OP_MUL || (m1->src[0] != rn && m1->src[1] != rn)) return 0;
    const ggml_tensor * w = m1->src[0] == rn ? m1->src[1] : m1->src[0];
    if (w->type != GGML_TYPE_F32 || ggml_nelements(w) != 128 || !ggml_is_contiguous(w) || !ggml_cuda_is_aligned(w, 16) || !ggml_are_same_shape(m1, rn)) return 0;
    const ggml_tensor * sg = next();
    if (!sg || sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || !ggml_are_same_shape(sg, rn)) return 0;
    const ggml_tensor * z = sg->src[0];
    if (z->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float) || !ggml_cuda_is_aligned(z, 16)) return 0;
    const ggml_tensor * m2 = next();
    if (!m2 || m2->op != GGML_OP_MUL || !((m2->src[0] == m1 && m2->src[1] == sg) || (m2->src[0] == sg && m2->src[1] == m1)) ||
            m2->type != GGML_TYPE_F32 || !ggml_is_contiguous(m2) || !ggml_cuda_is_aligned(m2, 16)) return 0;
    const int last = j - 1;
    if (ctx.read_after(cgraph, last, rn) || ctx.read_after(cgraph, last, m1) || ctx.read_after(cgraph, last, sg)) return 0;
    // a warp reads its rows before it writes one: the output may be exactly an input, not partly overlap one
    auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * pa = (const char *) a->data, * pb = (const char *) b->data;
        return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
    };
    auto same = [&](const ggml_tensor * a) { return a->data == m2->data && a->nb[1] == m2->nb[1] && a->nb[2] == m2->nb[2]; };
    if ((ov(m2, x) && !same(x)) || (ov(m2, z) && !same(z)) || ov(m2, w)) return 0;

    block_q8_1 * q8 = nullptr;
    const ggml_tensor * om = next();
    if (q8_cache && om && om->op == GGML_OP_MUL_MAT && ctx.curr_stream_no == 0) {
        const ggml_tensor * s0 = om->src[0], * s1 = om->src[1];
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (ggml_is_quantized(s0->type) && s1->type == GGML_TYPE_F32 && s1->data == m2->data && ggml_nbytes(s1) == ggml_nbytes(m2) && ggml_is_contiguous(s1) &&
                s1->ne[2] == 1 && s1->ne[3] == 1 && s1->ne[1] <= MMVQ_MAX_BATCH_SIZE && s1->ne[0] % MATRIX_ROW_PADDING == 0 &&
                (size_t) (s1->ne[1]*(s1->ne[0]/QK8_1))*sizeof(block_q8_1) <= GGML_CUDA_Q8_CACHE_SIZE &&
                !ggml_cuda_should_use_mmq_few(s0, s1, nullptr, om, cc) && ggml_cuda_should_use_mmvq(s0->type, cc, s1->ne[1])) {
            if (ctx.q8_cache_mem == nullptr) {
                CUDA_CHECK(cudaMalloc(&ctx.q8_cache_mem, GGML_CUDA_Q8_CACHE_N*GGML_CUDA_Q8_CACHE_SIZE));
            }
            const int slot = ctx.q8_cache_next;
            ctx.q8_cache_next = (ctx.q8_cache_next + 1) % GGML_CUDA_Q8_CACHE_N;
            ggml_cuda_q8_cache_entry & e = ctx.q8_cache[slot];
            e.base = gnf_base(s1); e.data = s1->data; e.epoch = ctx.q8_cache_epoch;
            memcpy(e.ne, s1->ne, sizeof(e.ne)); memcpy(e.nb, s1->nb, sizeof(e.nb));
            q8 = (block_q8_1 *) (ctx.q8_cache_mem + slot*GGML_CUDA_Q8_CACHE_SIZE);
        }
    }
    ggml_cuda_kernel_launch_own(gdn_out_fused, ggml_cuda_kernel_launch_params(dim3((unsigned) x->ne[1], (unsigned) x->ne[2]), dim3(32), (size_t) 0, ctx.stream()),
        (const float *) x->data, (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)), (const float *) w->data,
        (const float *) z->data, (int64_t) (z->nb[1]/sizeof(float)), (int64_t) (z->nb[2]/sizeof(float)), (float *) m2->data, q8, (int) x->ne[1],
        ggml_get_op_params_f32(rn, 0));
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "ggml_cuda_gdn_out_fuse: fused %d nodes (%d heads x %d tokens%s)\n", last - i + 1, (int) x->ne[1], (int) x->ne[2], q8 ? ", q8_1 into the cache" : ""); }
    return last - i;
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_vq2_sync(cuda_ctx->device);

    // GGML_CUDA_PRINT_NODES=N: print the first N nodes of the first graph with more than GGML_CUDA_PRINT_NODES_MIN (1000)
    // nodes (debug); GGML_CUDA_PRINT_NODES_SKIP=K: skip the first K such graphs
    static int print_nodes = [] { const char * e = getenv("GGML_CUDA_PRINT_NODES"); return e ? atoi(e) : 0; }();
    static const int print_min = [] { const char * e = getenv("GGML_CUDA_PRINT_NODES_MIN"); return e ? atoi(e) : 1000; }();
    static int print_skip = [] { const char * e = getenv("GGML_CUDA_PRINT_NODES_SKIP"); return e ? atoi(e) : 0; }();
    if (print_nodes > 0 && cgraph->n_nodes > print_min && print_skip-- <= 0) {
        for (int i = 0; i < std::min(print_nodes, cgraph->n_nodes); ++i) {
            const ggml_tensor * t = cgraph->nodes[i];
            fprintf(stderr, "node %4d %-16s %-28s [%lld,%lld,%lld] %s src0 %s src1 %s\n", i, ggml_op_desc(t), t->name,
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], ggml_type_name(t->type),
                t->src[0] ? t->src[0]->name : "-", t->src[1] ? t->src[1]->name : "-");
        }
        // GGML_CUDA_PRINT_NODES_COUNT=G: print G consecutive qualifying graphs (the decode splits), then stop
        static int print_count = [] { const char * e = getenv("GGML_CUDA_PRINT_NODES_COUNT"); return e ? atoi(e) : 1; }();
        fprintf(stderr, "---- end of graph (%d nodes)\n", cgraph->n_nodes);
        if (--print_count <= 0) {
            print_nodes = 0;
        }
    }

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            bool properties_changed;
            {
                LC_PROF(cgraph->n_nodes > 2000 ? "cuda.props_check.tgt" : "cuda.props_check.dft");
                properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
            }
            if (properties_changed && getenv("LC_GRAPH_CAP")) {
                fprintf(stderr, "lc-gchg t %lld key %p n_nodes %d n0 %s [%lld,%lld,%lld] warm %d reason %s\n", (long long) ggml_time_us(), graph_key,
                    cgraph->n_nodes, cgraph->nodes[0]->name, (long long) cgraph->nodes[0]->ne[0], (long long) cgraph->nodes[0]->ne[1],
                    (long long) cgraph->nodes[0]->ne[2], (int) graph->warmup_complete, lc_gcap_reason);
            }

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

#ifdef USE_CUDA_GRAPH
    // LC_GRAPH_EAGER=1 (diagnostic): count the eager runs by reason and first node, print the table every 1000
    if (!use_cuda_graph) {
        static const bool eg = getenv("LC_GRAPH_EAGER") != nullptr;
        if (eg) {
            static std::map<std::string, int> cnt; static int tot = 0;
            const char * why = !graph->is_enabled() ? "disabled" : (cgraph->uid != 0 && cgraph->uid == graph->uid) || ggml_cuda_graph_check_compability(cgraph) ?
                (graph->warmup_complete ? "props-changed" : "warmup") : "incompatible";
            std::string n0 = cgraph->nodes[0]->name; n0 = n0.substr(0, n0.find_first_of("0123456789"));
            cnt[std::string(why) + " | " + n0 + " | n" + std::to_string(cgraph->n_nodes > 2000 ? 9999 : cgraph->n_nodes / 50 * 50)]++;
            if (++tot % 1000 == 0) {
                fprintf(stderr, "lc-eager after %d:\n", tot);
                for (auto & kv : cnt) fprintf(stderr, "lc-eager %6d %s\n", kv.second, kv.first.c_str());
            }
        }
    }
#endif
    if (use_cuda_graph && cuda_graph_update_required && getenv("LC_GRAPH_CAP")) {
        const ggml_tensor * n0 = cgraph->nodes[0];
        fprintf(stderr, "lc-gcap t %lld key %p n_nodes %d n0 %s %s [%lld,%lld,%lld] last %s inst %zu reason %s\n",
            (long long) ggml_time_us(), graph_key, cgraph->n_nodes, ggml_op_desc(n0), n0->name, (long long) n0->ne[0], (long long) n0->ne[1],
            (long long) n0->ne[2], cgraph->nodes[cgraph->n_nodes-1]->name, graph->instances.size(), lc_gcap_reason[0] ? lc_gcap_reason : "none(warmup-done)");
    }
    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    // LLAMA_HOST_PROF: GPU time of each replayed or eager graph (events around it) and the GPU idle time before it
    // (from the end of the previous timed graph on any stream), named by the graph kinds. Read back without blocking
    // from a ring of 4 once the events are done; gaps > 20 ms (between requests) are left out. Capture passes are not
    // timed and break the chain.
    struct lc_gpu_ev { cudaEvent_t a = nullptr, b = nullptr; bool big = false, timed = false, done = true, chain = false; };
    static lc_gpu_ev lc_ev[4];
    static unsigned lc_ev_k = 0;
    const bool lc_time = llama_prof_on() && !(use_cuda_graph && cuda_graph_update_required);
    if (llama_prof_on()) {
        for (unsigned j = lc_ev_k >= 3 ? lc_ev_k - 3 : 0; j < lc_ev_k; ++j) {
            lc_gpu_ev & e = lc_ev[j % 4];
            if (e.done || cudaEventQuery(e.b) != cudaSuccess) { continue; }
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, e.a, e.b) != cudaSuccess) { e.done = true; continue; }
            llama_prof_add(e.big ? "gpu.graph.tgt" : "gpu.graph.dft", ms * 1e3);
            if (e.chain) {
                const lc_gpu_ev & p = lc_ev[(j + 3) % 4];
                if (cudaEventElapsedTime(&ms, p.b, e.a) == cudaSuccess && ms < 20.0f) {
                    llama_prof_add(p.big ? (e.big ? "gpu.idle.tgt>tgt" : "gpu.idle.tgt>dft") : (e.big ? "gpu.idle.dft>tgt" : "gpu.idle.dft>dft"), ms * 1e3);
                }
            }
            e.done = true;
        }
    }
    lc_gpu_ev * lc_cur = nullptr;
    if (lc_time) {
        lc_cur = &lc_ev[lc_ev_k % 4];
        if (!lc_cur->a) { CUDA_CHECK(cudaEventCreate(&lc_cur->a)); CUDA_CHECK(cudaEventCreate(&lc_cur->b)); }
        const lc_gpu_ev & p = lc_ev[(lc_ev_k + 3) % 4];
        // the previous slot must still hold the previous graph's events: timed, and read (or readable) before reuse
        lc_cur->chain = lc_ev_k > 0 && p.timed;
        if (!lc_cur->done) { lc_cur->chain = false; }
        CUDA_CHECK(cudaEventRecord(lc_cur->a, cuda_ctx->stream()));
        lc_cur->big = cgraph->n_nodes > 2000;
    } else if (llama_prof_on()) {
        lc_ev[(lc_ev_k + 3) % 4].timed = false;
    }

    {
    const bool lc_big = cgraph->n_nodes > 2000;
    LC_PROF(!use_cuda_graph ? (lc_big ? "cuda.eval_eager.tgt" : "cuda.eval_eager.dft") : cuda_graph_update_required ? (lc_big ? "cuda.eval_capture.tgt" : "cuda.eval_capture.dft") : (lc_big ? "cuda.launch.tgt" : "cuda.launch.dft"));
    // llama-moe (GGML_CUDA_SHEXP_STREAM): this graph's own regions in the stream context while it runs
    static const bool shexp_swap = getenv("GGML_CUDA_SHEXP_STREAM") != nullptr && atoi(getenv("GGML_CUDA_SHEXP_STREAM")) != 0;
    auto reg_it = shexp_swap ? cuda_ctx->stream_context().llm_regions.find(cgraph) : cuda_ctx->stream_context().llm_regions.end();
    if (shexp_swap) {
        cuda_ctx->stream_context().concurrent_events.clear();
        if (reg_it != cuda_ctx->stream_context().llm_regions.end()) {
            std::swap(cuda_ctx->stream_context().concurrent_events, reg_it->second);
        }
    }
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    if (shexp_swap && reg_it != cuda_ctx->stream_context().llm_regions.end()) {
        std::swap(cuda_ctx->stream_context().concurrent_events, reg_it->second);
    }
    }
    if (!lc_big_graph_for_lap(cgraph)) {
        llama_prof_lap("lap.draft_to_launch", true);
    }
    if (lc_cur) {
        CUDA_CHECK(cudaEventRecord(lc_cur->b, cuda_ctx->stream()));
        lc_cur->timed = true;
        lc_cur->done = false;
        lc_ev_k++;
    }

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    // GGML_CUDA_SHEXP_STREAM=1 (llama-moe, opt-in): the shared expert of each MoE layer on a second stream, beside everything between
    // its input and the DSV4_HC_POST that joins it (the routed experts, their host wait, in doorbell mode also the router and
    // the doorbell). The group: shared_expert_gate (MUL_MAT on X), ffn_shexp (MUL_MAT down of a GLU of two MUL_MATs on X), as
    // the post's add and gate inputs. Branch 1 = every other node of the region, branch 2 = the group; every tensor of the
    // region (and its sources) stays allocated until the join (alloc deps), so neither branch reuses memory the other still
    // uses. The runtime check (is_valid) still drops all regions if writes overlap. Takes the place of GGML_CUDA_GRAPH_OPT.
    // opt-in again since 2026-12-01: on by default it broke long prompts (W4 6k: out of memory in the CUDA pool, second
    // prompt TTFT 92 s); Qwen3.8 decode +3% without drafting, MTP and DS4.1 neutral
    static const bool shexp_stream = [] {
        const char * env = getenv("GGML_CUDA_SHEXP_STREAM");
        return env != nullptr && atoi(env) != 0;
    }();
    if (shexp_stream) {
        auto & regions = cuda_ctx->stream_context().llm_regions[cgraph];
        regions.clear();
        // regions (and their alloc deps) for every graph, CUDA graph or not: the scheduler sizes the compute buffers from
        // graphs reserved without CUDA graphs, and deps added only later made a decode graph outgrow its reservation (MTP
        // run, 6 MiB short with the MoE cache filling VRAM: out of memory)
        GGML_UNUSED(use_cuda_graph);
        ggml_cuda_set_device(cuda_ctx->device);
        std::unordered_map<const ggml_tensor *, int> idx;
        for (int k = 0; k < cgraph->n_nodes; ++k) {
            idx[cgraph->nodes[k]] = k;
        }
        auto noop = [](const ggml_tensor * t) {
            return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
                   t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE;
        };
        auto at = [&](const ggml_tensor * t) { auto it = idx.find(t); return it == idx.end() ? -1 : it->second; };
        int n_regions = 0;
        int prev_join = -1;
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * post = cgraph->nodes[j];
            if (post->op != GGML_OP_DSV4_HC_POST || post->src[4] == nullptr || post->src[5] == nullptr) continue;
            const ggml_tensor * down = post->src[4], * sgate = post->src[5];
            if (down->op != GGML_OP_MUL_MAT || sgate->op != GGML_OP_MUL_MAT) continue;
            const ggml_tensor * glu = down->src[1];
            if (glu->op != GGML_OP_GLU || glu->src[0] == nullptr || glu->src[1] == nullptr) continue;
            const ggml_tensor * gmm = glu->src[0], * umm = glu->src[1];
            const ggml_tensor * X = sgate->src[1];
            if (gmm->op != GGML_OP_MUL_MAT || umm->op != GGML_OP_MUL_MAT || gmm->src[1] != X || umm->src[1] != X) continue;
            // decode and verify windows only: in a prefill graph the deps would hold every activation of the region to the
            // join (+745 MiB at 4096 tokens), and its matmuls are large enough to fill the GPU alone
            if (ggml_nrows(X) > 8) continue;
            const ggml_tensor * grp[5] = { gmm, umm, glu, down, sgate };
            int lo = INT_MAX;
            bool ok = true;
            for (const ggml_tensor * t : grp) { const int k = at(t); if (k < 0 || k >= j) { ok = false; break; } lo = std::min(lo, k); }
            if (!ok) continue;
            // the fork: X's node when this graph computes it, else the first computed node of the graph after the previous join
            int fork = at(X);
            if (fork < 0) {
                fork = prev_join + 1;
                while (fork < lo && noop(cgraph->nodes[fork])) ++fork;
            }
            if (fork < 0 || fork >= lo || fork <= prev_join) continue;
            std::unordered_set<const ggml_tensor *> in_grp(grp, grp + 5);
            // the routed branch stays on the main stream (its CUDA pool and the q8 cache as usual), the group on stream 1: a
            // second stream's pool keeps what it grew during decode, and with the routed branch there (2026-11-30) it starved
            // the main pool on long prompts (W4 6k: out of memory)
            ggml_cuda_concurrent_event ev(1);
            ev.join_node = post;
            bool dep = false;
            for (int k = fork + 1; k < j && !dep; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                const bool g = in_grp.count(t) > 0;
                ev.stream_mapping[t] = g ? 1 : 0;
                ev.original_order.push_back(t);
                if (!g) {   // branch 1 must not read the group (nor views of it)
                    for (int s2 = 0; s2 < GGML_MAX_SRC; ++s2) {
                        const ggml_tensor * src = t->src[s2];
                        while (src && src->view_src) src = src->view_src;
                        if (src && in_grp.count(src)) { dep = true; break; }
                    }
                }
            }
            if (dep) continue;
            // keep every tensor of the region (and its sources) until the join
            for (int k = fork + 1; k < j; ++k) {
                ggml_tensor * t = cgraph->nodes[k];
                params->add_alloc_dep(params->user_data, t, cgraph->nodes[j]);
                for (int s2 = 0; s2 < GGML_MAX_SRC; ++s2) {
                    if (t->src[s2]) params->add_alloc_dep(params->user_data, t->src[s2], cgraph->nodes[j]);
                }
            }
            ev.first_node = cgraph->nodes[fork + 1];
            regions.emplace(cgraph->nodes[fork], std::move(ev));
            prev_join = j;
            n_regions++;
        }
        static bool said = false;
        if (!said && n_regions > 0) { said = true; fprintf(stderr, "ggml_cuda: shared expert on a second stream: %d regions in a graph of %d nodes\n", n_regions, cgraph->n_nodes); }
        return;
    }

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

#if defined(GGML_USE_HIP) && !defined(cudaHostRegisterMapped)
#define cudaHostRegisterMapped hipHostRegisterMapped // not in vendors/hip.h at the base commit
#endif

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    // mapped too: the MoE cache's GPU fetch reads experts in place (LLAMA_MOE_GPU_FETCH)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly);
    if (err == cudaErrorNotSupported) {
        // read-only registration is not available everywhere (asrok/rome: Linux 6.8, driver 615); writable memory still registers
        (void)cudaGetLastError();
        err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterMapped);
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

// MoE cache GPU fetch (LLAMA_MOE_GPU_FETCH): a cache view (the src0 of a layer's MUL_MAT_ID) -> the device address of the
// layer's experts in pinned host memory; a negative id -(e+1) makes the MMVQ kernels read expert e there in place.
// Registered at the cache's init, read at kernel launch (the views live as long as the cache)
static std::unordered_map<const ggml_tensor *, const char *> g_moe_fetch_host;

const char * ggml_cuda_moe_fetch_host(const ggml_tensor * t) {
    if (g_moe_fetch_host.empty()) {
        return nullptr;
    }
    const auto it = g_moe_fetch_host.find(t);
    return it != g_moe_fetch_host.end() ? it->second : nullptr;
}

static bool ggml_backend_cuda_moe_fetch_register(const ggml_tensor * view, const void * host_base) {
    void * dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, const_cast<void *>(host_base), 0) != cudaSuccess || dp == nullptr) {
        (void)cudaGetLastError();
        return false;
    }
    // the device address must read the host bytes (checked once per view: the first 4 KiB)
    {
        std::vector<uint8_t> chk(4096);
        if (cudaMemcpy(chk.data(), dp, chk.size(), cudaMemcpyDeviceToHost) != cudaSuccess || memcmp(chk.data(), host_base, chk.size()) != 0) {
            (void)cudaGetLastError();
            GGML_LOG_WARN("%s: %s: the device address %p of host %p does not read the same bytes\n", __func__, view->name, dp, host_base);
            return false;
        }
    }
    g_moe_fetch_host[view] = (const char *) dp;
    return true;
}

// the largest MUL_MAT_ID batch MMVQ takes for a type on the current device: GPU-fetch graphs must not be larger (MMQ
// does not read in place)
static int ggml_backend_cuda_moe_fetch_max_batch(int type) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return ggml_is_quantized((ggml_type) type) ? get_mmvq_mmid_max_batch((ggml_type) type, cc) : 0;
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, b->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(op, GGML_MUL_MAT_ID_RANGED_PARAM)) {
                    // out-of-range ids: MMQ only, which the small-batch MMVQ path and unsupported types do not reach
                    const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                    // VQ2: vq2-mm (NVIDIA), else the synchronous fallback, which skips them too
                    return b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && op->ne[2] > MMVQ_MAX_BATCH_SIZE &&
                        (ggml_cuda_should_use_mmq(a->type, cc, 1, INT64_MAX) || a->type == GGML_TYPE_VQ2);
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_VQ2:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            if (ggml_get_op_params_i32(op, 1) == 2) {
                return ggml_cuda_hc_basalt_supported(op);
            }
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_HOST_ADD:
        case GGML_OP_MOE_DOORBELL:
        case GGML_OP_GET_ROWS_HOST:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_set_tensors_packed") == 0) {
        return (void *)ggml_backend_cuda_set_tensors_packed;
    }
    if (strcmp(name, "ggml_backend_get_tensors_packed") == 0) {
        return (void *)ggml_backend_cuda_get_tensors_packed;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_moe_fetch_register") == 0) {
        return (void *)ggml_backend_cuda_moe_fetch_register;
    }
    if (strcmp(name, "ggml_backend_moe_fetch_max_batch") == 0) {
        return (void *)ggml_backend_cuda_moe_fetch_max_batch;
    }
    if (strcmp(name, "ggml_backend_cuda_copy_batch_async") == 0) {
        return (void *)ggml_backend_cuda_copy_batch_async;
    }
    if (strcmp(name, "ggml_backend_cuda_event_done") == 0) {
        return (void *)ggml_backend_cuda_event_done;
    }
    if (strcmp(name, "ggml_backend_cuda_copy_ptr_async") == 0) {
        return (void *)ggml_backend_cuda_copy_ptr_async;
    }
    if (strcmp(name, "ggml_backend_cuda_pool_trim") == 0) {
        return (void *)ggml_backend_cuda_pool_trim;
    }
    if (strcmp(name, "ggml_backend_cuda_gather_copy") == 0) {
        return (void *)ggml_backend_cuda_gather_copy;
    }
    if (strcmp(name, "ggml_backend_cuda_moe_fetch_blobs") == 0) {
        return (void *)ggml_backend_cuda_moe_fetch_blobs;
    }
    if (strcmp(name, "ggml_backend_cuda_host_ptr_device") == 0) {
        return (void *)ggml_backend_cuda_host_ptr_device;
    }
    if (strcmp(name, "ggml_backend_cuda_buft_cc") == 0) {
        return (void *)ggml_backend_cuda_buft_cc;
    }
    if (strcmp(name, "ggml_backend_cuda_vmm_chunk") == 0) {
        return (void *)ggml_backend_cuda_vmm_chunk;
    }
    if (strcmp(name, "ggml_backend_cuda_vmm_buffer_alloc") == 0) {
        return (void *)ggml_backend_cuda_vmm_buffer_alloc;
    }
    if (strcmp(name, "ggml_backend_cuda_vmm_buffer_set_large") == 0) {
        return (void *)ggml_backend_cuda_vmm_buffer_set_large;
    }
    if (strcmp(name, "ggml_backend_cuda_vmm_buffer_remap") == 0) {
        return (void *)ggml_backend_cuda_vmm_buffer_remap;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
