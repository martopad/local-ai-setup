#pragma once
// M3.1 GPU runtime plumbing: device-resident weight spans + tensor arena +
// H2D/D2H. Modeled on the DS4 ds4_rocm_runtime.hip.hpp but simplified: M3 has
// no F16 hot-row padding and no compressed KV caches, so this carries only the
// weight-residency + activation-arena + transfer core.
//
// Weight residency model (same as DS4): the GGUF is host-mmap'd; each tensor
// span is made device-resident as a <=1 GiB chunk. Placement (device vs
// managed memory) is decided ONCE from the total weight size by
// gufo::hip::WeightAllocator, so a box that can't hold the model in GTT falls
// back to managed memory and demand-pages. Kernels read weights through
// m3_model_range_ptr(offset, bytes) -> device pointer, never via per-step H2D.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <string>
#include <span>

#include <gufo/ext/experimental/managed_alloc.hpp>
#include "src/core/hip/weight_upload.hpp"

namespace gufo::models::minimax_m3::gpu {

constexpr uint64_t kMaxSpanBytes = 1ull << 30;  // 1 GiB max residency chunk

struct Range {
  const void* host_base;
  uint64_t offset;
  uint64_t bytes;
  char* device_ptr;
};

// Single-model-per-process globals (mirrors the DS4 runtime).
inline const void* g_host_base = nullptr;
inline uint64_t g_registered_size = 0;
inline std::unique_ptr<gufo::hip::WeightAllocator> g_weight_alloc;
inline std::unique_ptr<gufo::hip::WeightUpload> g_uploader;
inline std::vector<Range> g_ranges;
inline std::unordered_map<uint64_t, size_t> g_range_by_offset;
inline std::vector<void*> g_allocs;

// Register the model mmap and decide weight placement once.
inline void ModelRegister(const void* host_base, uint64_t size,
                          uint64_t total_weight_bytes,
                          const core::GgufMappedRegion* regions,
                          uint32_t n_regions) {
  g_host_base = host_base;
  g_registered_size = size;
  g_weight_alloc =
      std::make_unique<gufo::hip::WeightAllocator>(total_weight_bytes);
  g_ranges.clear();
  g_range_by_offset.clear();
  g_uploader.reset();
  if (regions && n_regions > 0) {
    std::string err;
    g_uploader = gufo::hip::WeightUpload::Create(
        std::span<const core::GgufMappedRegion>(regions, n_regions), &err);
    if (!g_uploader)
      fprintf(stderr, "m3gpu: weight uploader create failed: %s\n",
              err.c_str());
  }
}

inline bool AllocSpan(uint64_t bytes, void** out_ptr) {
  void* p = nullptr;
  hipError_t e = gufo::hip::AllocateManaged(&p, bytes);
  if (e != hipSuccess) return false;
  *out_ptr = p;
  g_allocs.push_back(p);
  return true;
}

// Make [offset, offset+bytes) of the model device-resident and populated.
inline bool CacheModelRange(uint64_t offset, uint64_t bytes,
                            const char* label) {
  if (bytes == 0) return true;
  if (offset >= g_registered_size || offset + bytes > g_registered_size)
    return false;
  void* dev = nullptr;
  if (!AllocSpan(bytes, &dev)) return false;
  const char* src = static_cast<const char*>(g_host_base) + offset;
  {
    const uint64_t kChunk = 64ull << 20;
    auto* d = static_cast<char*>(dev);
    for (uint64_t off = 0; off < bytes; off += kChunk) {
      const uint64_t c = std::min<uint64_t>(kChunk, bytes - off);
      if (hipMemcpy(d + off, src + off, c, hipMemcpyHostToDevice) != hipSuccess) {
        fprintf(stderr, "m3gpu: cache range %s @%llu H2D failed\n",
                label ? label : "?", (unsigned long long)offset);
        return false;
      }
    }
  }
  g_ranges.push_back(Range{g_host_base, offset, bytes,
                           static_cast<char*>(dev)});
  g_range_by_offset[offset] = g_ranges.size() - 1;
  return true;
}

// Resolve (offset, bytes) -> device pointer. Exact-hit fast path, then
// containment scan; nullptr if the range is not resident.
inline const char* ModelRangePtr(uint64_t offset, uint64_t bytes) {
  if (bytes == 0) return static_cast<const char*>(g_host_base) + offset;
  auto exact = g_range_by_offset.find(offset);
  if (exact != g_range_by_offset.end()) {
    const Range& r = g_ranges[exact->second];
    if (r.host_base == g_host_base && bytes <= r.bytes) return r.device_ptr;
  }
  for (const Range& r : g_ranges) {
    if (r.host_base == g_host_base && offset >= r.offset &&
        offset + bytes <= r.offset + r.bytes)
      return r.device_ptr + (offset - r.offset);
  }
  return nullptr;
}

inline bool ModelRangeIsCached(uint64_t offset, uint64_t bytes) {
  return ModelRangePtr(offset, bytes) != nullptr;
}

// ---- Tensor arena (activations + KV cache) ----
struct Tensor {
  void* ptr;
  uint64_t bytes;
};

inline Tensor AllocTensor(uint64_t bytes, const char* what,
                          bool device = false) {
  void* p = nullptr;
  // Managed memory (the Strix Halo default for large models): a ~92 GiB
  // model is exactly the "very large device-only" case where hipMalloc/GTT
  // makes the iGPU unresponsive. Managed pages are filled by the WeightUpload
  // disk->device pipeline below (a GPU copy that maps the pages into the GPU
  // GTT), which is why managed + WeightUpload works where CPU-memcpy faulted.
  // Weights (device=false): managed memory (Strix Halo default for large
  // models) -- filled by the WeightUpload GPU pipeline. Activations/KV
  // (device=true): small, so plain device (GTT) memory, always mapped.
  hipError_t e = device ? hipMalloc(&p, (size_t)bytes)
                        : gufo::hip::AllocateManaged(&p, bytes);
  if (e != hipSuccess) {
    fprintf(stderr, "m3gpu: tensor alloc %s (%llu B) failed\n",
            what ? what : "?", (unsigned long long)bytes);
    return Tensor{nullptr, bytes};
  }
  g_allocs.push_back(p);
  return Tensor{p, bytes};
}

inline Tensor TensorView(const Tensor& parent, uint64_t offset,
                        uint64_t bytes) {
  return Tensor{static_cast<char*>(parent.ptr) + offset, bytes};
}

inline bool TensorWrite(const Tensor& t, const void* host, uint64_t bytes) {
  if (!t.ptr || bytes > t.bytes) return false;
  return hipMemcpy(t.ptr, host, bytes, hipMemcpyHostToDevice) == hipSuccess;
}

inline bool TensorRead(const Tensor& t, void* host, uint64_t bytes) {
  if (!t.ptr || bytes > t.bytes) return false;
  return hipMemcpy(host, t.ptr, bytes, hipMemcpyDeviceToHost) == hipSuccess;
}

inline bool TensorCopy(const Tensor& dst, const Tensor& src,
                       uint64_t bytes) {
  if (!dst.ptr || !src.ptr || bytes > dst.bytes || bytes > src.bytes)
    return false;
  return hipMemcpy(dst.ptr, src.ptr, bytes, hipMemcpyDeviceToDevice) ==
         hipSuccess;
}

inline void Flush() {
  hipDeviceSynchronize();
}

// ---- Per-tensor device table (named access) ----
// M3 C3 is sharded (multiple mapped regions) and the runner references weights
// by name, so we stage each tensor's bytes to its own device buffer keyed by
// name. RegisterTensor is called once per tensor at model load; the GPU
// encoder then reads weights through GetTensor(name).ptr.
inline std::unordered_map<std::string, Tensor> g_tensor_dev;

// Chunked host->device copy. A single multi-GB hipMemcpy can stall the
// gfx1151 iGPU DMA engine; 64 MiB chunks complete reliably.
inline const char* M3H2DChunked(void* dst, const void* src, uint64_t bytes) {
  const uint64_t kChunk = 64ull << 20;
  auto* d = static_cast<char*>(dst);
  auto* so = static_cast<const char*>(src);
  for (uint64_t off = 0; off < bytes; off += kChunk) {
    const uint64_t c = std::min<uint64_t>(kChunk, bytes - off);
    if (hipMemcpy(d + off, so + off, c, hipMemcpyHostToDevice) != hipSuccess)
      return hipGetErrorString(hipGetLastError());
  }
  return nullptr;
}

// Small activation / KV allocations: device (GTT) memory, always mapped.
inline Tensor AllocDeviceTensor(uint64_t bytes, const char* what) {
  return AllocTensor(bytes, what, /*device=*/true);
}

inline void RegisterTensor(const char* name, const void* host,
                          uint64_t bytes) {
  if (bytes == 0) return;
  Tensor t = AllocTensor(bytes, name, /*device=*/false);
  if (!t.ptr) {
    fprintf(stderr, "m3gpu: register %s (%llu B) alloc failed\n", name,
            (unsigned long long)bytes);
    return;
  }
  // Populate via the WeightUpload disk->device pipeline (proven on this
  // iGPU; it never touches the mmap source). Fall back to chunked H2D only
  // when there is no uploader (in-memory reader).
  if (g_uploader) {
    std::string uerr;
    if (!g_uploader->CopyMapped(host, bytes, t.ptr, &uerr))
      fprintf(stderr, "m3gpu: register %s upload failed: %s\n", name,
              uerr.c_str());
  } else if (const char* err = M3H2DChunked(t.ptr, host, bytes)) {
    fprintf(stderr, "m3gpu: register %s H2D failed: %s\n", name, err);
  }
  g_tensor_dev[name] = t;
}

inline bool FinishWeights(std::string* error = nullptr) {
  if (!g_uploader) return true;
  std::string local;
  std::string* e = error ? error : &local;
  if (!g_uploader->Finish(e)) {
    fprintf(stderr, "m3gpu: weight finish failed: %s\n", e->c_str());
    return false;
  }
  return true;
}

inline const Tensor& GetTensor(const char* name) {
  static const Tensor kEmpty{nullptr, 0};
  auto it = g_tensor_dev.find(name);
  return it != g_tensor_dev.end() ? it->second : kEmpty;
}

inline bool HasTensor(const char* name) {
  return g_tensor_dev.count(name) > 0;
}

}  // namespace gufo::models::minimax_m3::gpu
