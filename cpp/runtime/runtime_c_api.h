// Copyright 2026 Crossfade Authors.
// Pure binary C ABI for `libcrossfade_runtime.so` (zero JSON, zero exceptions,
// zero scheduling-policy dependencies).

#ifndef CROSSFADE_RUNTIME_RUNTIME_C_API_H_
#define CROSSFADE_RUNTIME_RUNTIME_C_API_H_

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CfRuntimeStatus {
  CF_OK = 0,
  CF_ERR_RUNTIME = 1,
  CF_ERR_OOM = 2,
  CF_ERR_INVALID_ARG = 3,
} CfRuntimeStatus;

// Matches `crossfade::runtime::VmmStats` byte-for-byte (18 core fields).
typedef struct CfVmmStatsC {
  uint64_t pool_total_bytes;
  uint64_t pool_free_bytes;
  uint64_t kv_free_bytes;
  uint64_t kv_mapped_pages;
  uint64_t kv_swapped_pages;
  uint64_t kv_swap_outs;
  uint64_t kv_swap_ins;
  uint64_t kv_swap_d2h_bytes;
  uint64_t kv_swap_h2d_bytes;
  uint64_t transient_live_allocs;
  uint64_t transient_peak_handles;
  uint64_t expert_resident_layers;
  uint64_t expert_evictions_kv;
  uint64_t expert_evictions_transient;
  uint64_t expert_wait_stalls;
  uint64_t expert_h2d_bytes;
  uint64_t super_to_fine_carves;
  uint64_t fine_to_super_coalesces;
} CfVmmStatsC;

typedef struct CfVmmConfigC {
  int device;
  size_t super_pool_mib;
  size_t fine_kv_pool_mib;
  size_t super_handle_mib;
  size_t transient_va_gib;
  size_t kv_va_gib;
  int allow_overflow;
  int simulated;
  int materialize_sim_va;
  double kv_swap_high_watermark;
  double kv_swap_low_watermark;
  double kv_swap_min_idle_s;
  uint64_t max_pool_bytes;
  int prefer_kv_swap_over_expert_evict;
} CfVmmConfigC;

typedef struct CfMirrorInfoC {
  uint64_t ptr;
  size_t nbytes;
  int fd;
  int numa_node;
  uint64_t inode;
  int numa_bound;
  int is_pinned;
} CfMirrorInfoC;

typedef struct cf_vmm_handle cf_vmm_t;
typedef struct cf_mirror_handle cf_mirror_t;
typedef struct cf_h2d_lock_handle cf_h2d_lock_t;
typedef struct cf_transport_handle cf_transport_t;
typedef struct cf_mem_bus_handle cf_mem_bus_t;

// --- Error & buffer release ---
const char* cf_last_error(void);
int cf_last_error_code(void);
void cf_free_bytes(uint8_t* p);

// --- TriPoolVMM ---
cf_vmm_t* cf_vmm_create(const CfVmmConfigC* cfg);
void cf_vmm_destroy(cf_vmm_t* h);
int cf_vmm_shutdown(cf_vmm_t* h);
void cf_vmm_get_stats(cf_vmm_t* h, CfVmmStatsC* out);
void cf_vmm_reset_suite_stats(cf_vmm_t* h);
int cf_vmm_quick_pool_bytes(cf_vmm_t* h, uint64_t* pool_total,
                            uint64_t* pool_free, uint64_t* kv_free);
uint64_t cf_vmm_kv_free_bytes(cf_vmm_t* h, int for_dit,
                              uint64_t extra_driver_free_bytes);
size_t cf_vmm_coalesce_fine_to_super(cf_vmm_t* h, size_t max_super);
size_t cf_vmm_release_free_overflow(cf_vmm_t* h, size_t target_bytes);

void cf_vmm_scope_begin(cf_vmm_t* h);
int cf_vmm_scope_end(cf_vmm_t* h, void* stream);
void* cf_vmm_transient_alloc(cf_vmm_t* h, ssize_t size, void* stream);
void cf_vmm_transient_free(cf_vmm_t* h, void* ptr, ssize_t size, void* stream);

uint64_t cf_vmm_kv_session_create(cf_vmm_t* h);
void cf_vmm_kv_session_destroy(cf_vmm_t* h, uint64_t session_id);
void cf_vmm_kv_session_set_pinned(cf_vmm_t* h, uint64_t session_id, int pinned);
int cf_vmm_kv_session_mark_active(cf_vmm_t* h, uint64_t session_id,
                                  void* stream);
size_t cf_vmm_kv_session_mark_thinking(cf_vmm_t* h, uint64_t session_id,
                                       const int32_t* region_ids,
                                       const size_t* valid_bytes,
                                       size_t num_regions,
                                       int trigger_watermark, void* stream);
int cf_vmm_kv_session_any_swapped(cf_vmm_t* h, uint64_t session_id);
size_t cf_vmm_reclaim_thinking_kv(cf_vmm_t* h, size_t target_bytes, int sync,
                                  const uint64_t* exclude_sessions,
                                  size_t n_excludes, void* stream);
size_t cf_vmm_maybe_evict_watermark(cf_vmm_t* h, int sync,
                                    const uint64_t* exclude_sessions,
                                    size_t n_excludes,
                                    size_t extra_needed_bytes, int for_dit,
                                    void* stream);

int32_t cf_vmm_kv_region_alloc(cf_vmm_t* h, size_t max_va_bytes,
                               uint64_t session_id);
uint64_t cf_vmm_kv_region_ensure(cf_vmm_t* h, int32_t region_id,
                                 size_t needed_bytes, void* stream);
uint64_t cf_vmm_kv_region_va(cf_vmm_t* h, int32_t region_id);
size_t cf_vmm_kv_region_mapped_bytes(cf_vmm_t* h, int32_t region_id);
int cf_vmm_kv_regions_free_batch(cf_vmm_t* h, const int32_t* region_ids,
                                 size_t count, void* stream);
int cf_vmm_kv_region_swap_out_async(cf_vmm_t* h, int32_t region_id,
                                    size_t valid_bytes, void* compute_stream);
int cf_vmm_kv_region_swap_in_async(cf_vmm_t* h, int32_t region_id,
                                   void* target_stream);
int cf_vmm_kv_region_is_swapped(cf_vmm_t* h, int32_t region_id);
int cf_vmm_kv_region_host_swap_view(cf_vmm_t* h, int32_t region_id,
                                    uint64_t* out_host_ptr,
                                    size_t* out_valid_bytes);
int cf_vmm_kv_flush_swaps(cf_vmm_t* h);

int cf_vmm_expert_register(cf_vmm_t* h, int num_layers,
                           const size_t* layer_strides_mib,
                           void* host_pinned_base, size_t host_bytes);
uint64_t cf_vmm_expert_layer_va(cf_vmm_t* h, int expert_id, int layer_idx);
size_t cf_vmm_expert_layer_stride_bytes(cf_vmm_t* h, int expert_id,
                                        int layer_idx);
int cf_vmm_expert_set_pinned(cf_vmm_t* h, int expert_id, int pinned);
int cf_vmm_expert_set_host_mirror(cf_vmm_t* h, int expert_id,
                                  void* host_pinned_base, size_t host_bytes);
int cf_vmm_expert_set_layer_used_bytes(cf_vmm_t* h, int expert_id,
                                       int layer_idx, size_t used_bytes);
int cf_vmm_expert_load_sync(cf_vmm_t* h, int expert_id, int start_layer,
                            int end_layer);
int cf_vmm_expert_prefetch_async(cf_vmm_t* h, int expert_id, int start_layer,
                                 int end_layer);
int cf_vmm_expert_wait_layer(cf_vmm_t* h, int expert_id, int layer_idx,
                             void* compute_stream);
int cf_vmm_expert_sync_h2d(cf_vmm_t* h, int expert_id);
int cf_vmm_expert_evict_range(cf_vmm_t* h, int expert_id, int start_layer,
                              int end_layer, void* stream);
int cf_vmm_expert_is_resident(cf_vmm_t* h, int expert_id, int layer_idx);
int cf_vmm_expert_resident_count(cf_vmm_t* h, int expert_id);
size_t cf_vmm_ensure_expert_headroom(cf_vmm_t* h, int expert_id,
                                     size_t needed_bytes,
                                     const uint64_t* exclude_sessions,
                                     size_t n_excludes, void* stream);

// --- Direct CUDA Driver memcpy helpers & PyTorch CUDAPluggableAllocator hooks ---
int cf_cuda_memcpy_htod(int device, uint64_t dst_va, const void* src_host,
                        size_t nbytes);
int cf_cuda_memcpy_dtoh(int device, void* dst_host, uint64_t src_va,
                        size_t nbytes);
void* cf_alloc(ssize_t size, int device, void* stream);
void cf_free(void* ptr, ssize_t size, int device, void* stream);

// --- NumaMirror & H2dLock ---
cf_mirror_t* cf_mirror_create(size_t nbytes, int numa_node, const char* name,
                              const void* populate_data, size_t populate_len);
cf_mirror_t* cf_mirror_attach_proc_fd(int leader_pid, int leader_fd,
                                      size_t nbytes, int numa_node);
void cf_mirror_destroy(cf_mirror_t* m);
int cf_mirror_info(const cf_mirror_t* m, CfMirrorInfoC* out);
int cf_mirror_pin_cuda(cf_mirror_t* m, int simulated);
void cf_mirror_unpin_cuda(cf_mirror_t* m);
int cf_mirror_write(cf_mirror_t* m, size_t offset, const void* src, size_t len);
int cf_mirror_read(const cf_mirror_t* m, size_t offset, void* dst, size_t len);
double cf_mirror_stream_h2d_gbps(cf_mirror_t* m, uint64_t dst_dev_ptr,
                                 size_t dst_nbytes, size_t chunk_bytes,
                                 void* cuda_stream);

cf_h2d_lock_t* cf_h2d_lock_create(const int* gpu_ids, const int* group_ids,
                                  size_t count, int max_concurrent_per_half,
                                  const char* lock_dir);
void cf_h2d_lock_destroy(cf_h2d_lock_t* l);
int cf_h2d_lock_acquire_thread(cf_h2d_lock_t* l, int gpu_id);
void cf_h2d_lock_release_thread(cf_h2d_lock_t* l, int gpu_id);
int cf_h2d_lock_acquire_flock(cf_h2d_lock_t* l, int gpu_id, int* out_group_id);
void cf_h2d_lock_release_flock(int fd);

// --- PeerTransport (NCCL / TCP / InMemory) ---
int cf_nccl_generate_uid(const char* hint_lib_path, uint8_t out_uid_128[128]);
cf_transport_t* cf_nccl_create(int rank, int world_size,
                               const uint8_t uid_128[128], int device_index,
                               const char* hint_lib_path);
cf_transport_t* cf_tcp_create(int rank, int world_size, const char* bind_host);
int cf_tcp_bound_port(const cf_transport_t* t);
int cf_tcp_set_peer(cf_transport_t* t, int peer_rank, const char* host,
                    int port);

cf_mem_bus_t* cf_mem_bus_create(int world_size);
void cf_mem_bus_destroy(cf_mem_bus_t* b);
cf_transport_t* cf_mem_bus_endpoint(cf_mem_bus_t* b, int rank);
int cf_mem_bus_put_shm(cf_mem_bus_t* b, const char* name, const void* data,
                       size_t nbytes);
size_t cf_mem_bus_pop_shm(cf_mem_bus_t* b, const char* name, uint8_t** out_buf);

double cf_transport_send(cf_transport_t* t, const void* src_ptr, size_t nbytes,
                         int dst_rank, void* cuda_stream, int sync_stream);
int cf_transport_recv(cf_transport_t* t, void* dst_ptr, size_t nbytes,
                      int src_rank, void* cuda_stream, int sync_stream,
                      size_t* out_actual_bytes, double* out_elapsed_ms);
int cf_transport_wait_event(cf_transport_t* t, void* cu_event,
                            void* cuda_stream);
int cf_transport_record_event(cf_transport_t* t, void* cu_event,
                              void* cuda_stream);
int cf_transport_sync_stream(cf_transport_t* t, void* cuda_stream);
void cf_transport_close(cf_transport_t* t);
void cf_transport_destroy(cf_transport_t* t);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // CROSSFADE_RUNTIME_RUNTIME_C_API_H_
