#pragma once

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MsErrorCode {
    MS_OK = 0,
    MS_ERR_RUNTIME = 1,
    MS_ERR_OOM = 2,
    MS_ERR_INVALID_ARG = 3
} MsErrorCode;

// Must match `morphserve::vmm::UnifiedVmmStatsPod` layout byte-for-byte.
typedef struct UnifiedVmmStatsC {
    uint64_t min_granularity_bytes;
    uint64_t super_handle_bytes;

    uint64_t super_pool_total_handles;
    uint64_t super_pool_free_handles;
    uint64_t fine_pool_total_pages;
    uint64_t fine_pool_free_pages;

    uint64_t kv_mapped_pages_current;
    uint64_t kv_mapped_pages_peak;
    uint64_t super_to_fine_carves;

    uint64_t transient_mapped_handles_current;
    uint64_t transient_mapped_handles_peak;
    uint64_t transient_live_allocs;
    uint64_t transient_alloc_calls;
    uint64_t transient_free_calls;
    uint64_t transient_scope_flushes;

    uint64_t expert_mapped_handles_current;
    uint64_t expert_resident_layers_total;
    uint64_t expert_prefetch_layers_completed;
    uint64_t expert_wait_calls;
    uint64_t expert_wait_stalls;
    uint64_t expert_manual_evictions;
    uint64_t expert_auto_evictions_for_transient;
    uint64_t expert_auto_evictions_for_kv;
    uint64_t expert_h2d_bytes_total;

    uint64_t overflow_creates;
    double transient_map_us;
    double transient_unmap_us;
    double expert_map_us;
    double expert_unmap_us;
    double expert_h2d_submit_us;

    uint64_t fine_to_super_bundles;
    uint64_t transient_fine_bundles_current;
    uint64_t expert_fine_bundles_current;
    uint64_t pool_total_bytes;
    uint64_t pool_free_bytes;
    uint64_t expert_unpinned_bytes;
    uint64_t kv_free_bytes;
    uint64_t kv_dit_headroom_bytes;

    uint64_t kv_swapped_pages_current;
    uint64_t kv_swapped_bytes_current;
    uint64_t kv_swap_outs_total;
    uint64_t kv_swap_ins_total;
    uint64_t kv_swap_d2h_bytes_total;
    uint64_t kv_swap_h2d_bytes_total;
    uint64_t kv_host_pinned_pool_bytes;
    uint64_t kv_swap_in_sessions_total;
    double kv_swap_in_us_total;
    double kv_swap_in_p95_us;
    uint64_t expert_wait_us;
} UnifiedVmmStatsC;

typedef struct MsVmmConfigC {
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
    int kv_vmm_only;
} MsVmmConfigC;

typedef struct MsMirrorInfoC {
    uint64_t ptr;
    size_t nbytes;
    int fd;
    int numa_node;
    uint64_t inode;
    int numa_bound;
    int is_pinned;
} MsMirrorInfoC;

typedef struct ms_vmm_handle ms_vmm_t;
typedef struct ms_mirror_handle ms_mirror_t;
typedef struct ms_pacer_handle ms_pacer_t;
typedef struct ms_transport_handle ms_transport_t;
typedef struct ms_mem_bus_handle ms_mem_bus_t;
typedef struct ms_edf_handle ms_edf_t;
typedef struct ms_router_handle ms_router_t;
typedef struct ms_ctrl_handle ms_ctrl_t;
typedef struct ms_gpu_queue_handle ms_gpu_queue_t;

// Error handling & heap buffer release
const char* ms_last_error(void);
int ms_last_error_code(void);
void ms_free_cstr(char* p);
void ms_free_bytes(uint8_t* p);

// --- Instance-owned TriPoolVMM C API ---
ms_vmm_t* ms_vmm_create(const MsVmmConfigC* cfg);
void ms_vmm_destroy(ms_vmm_t* h);
int ms_vmm_shutdown(ms_vmm_t* h);
int ms_vmm_is_simulated(const ms_vmm_t* h);
int ms_vmm_device(const ms_vmm_t* h);
void ms_vmm_get_stats(ms_vmm_t* h, UnifiedVmmStatsC* out);
int ms_vmm_quick_pool_bytes(
    ms_vmm_t* h, uint64_t* out_pool_total_bytes, uint64_t* out_pool_free_bytes, uint64_t* out_kv_free_bytes);
void ms_vmm_reset_suite_stats(ms_vmm_t* h);
uint64_t ms_vmm_kv_free_bytes(ms_vmm_t* h, int for_dit, uint64_t extra_driver_free_bytes);
uint64_t ms_vmm_sync_kv_free_bytes(ms_vmm_t* h, int for_dit, uint64_t extra_driver_free_bytes);

void ms_vmm_scope_begin(ms_vmm_t* h);
int ms_vmm_scope_end(ms_vmm_t* h, void* stream);
void* ms_vmm_transient_alloc(ms_vmm_t* h, ssize_t size, void* stream);
void ms_vmm_transient_free(ms_vmm_t* h, void* ptr, ssize_t size, void* stream);

uint64_t ms_vmm_kv_va_base(ms_vmm_t* h);
int32_t ms_vmm_kv_alloc_page(ms_vmm_t* h);
int ms_vmm_kv_free_page(ms_vmm_t* h, int32_t slot_idx, void* stream);

uint64_t ms_vmm_kv_session_create(ms_vmm_t* h);
void ms_vmm_kv_session_destroy(ms_vmm_t* h, uint64_t session_id);
void ms_vmm_kv_session_touch(ms_vmm_t* h, uint64_t session_id);
void ms_vmm_kv_session_set_pinned(ms_vmm_t* h, uint64_t session_id, int pinned);
int ms_vmm_kv_session_mark_active(ms_vmm_t* h, uint64_t session_id, void* stream);
size_t ms_vmm_kv_session_mark_thinking(
    ms_vmm_t* h, uint64_t session_id, const int32_t* region_ids,
    const size_t* valid_bytes, size_t num_regions, int trigger_watermark, void* stream);
size_t ms_vmm_reclaim_thinking_kv_bytes_multi(
    ms_vmm_t* h, size_t target_reclaim_bytes, int sync,
    const uint64_t* exclude_session_ids, size_t num_excludes, void* stream);
size_t ms_vmm_maybe_evict_watermark_multi(
    ms_vmm_t* h, int sync, const uint64_t* exclude_session_ids, size_t num_excludes,
    size_t extra_needed_bytes, int for_dit, void* stream);

int32_t ms_vmm_kv_region_alloc(ms_vmm_t* h, size_t max_va_bytes, uint64_t session_id);
uint64_t ms_vmm_kv_region_ensure(ms_vmm_t* h, int32_t region_id, size_t needed_bytes, void* stream);
uint64_t ms_vmm_kv_region_va(ms_vmm_t* h, int32_t region_id);
size_t ms_vmm_kv_region_mapped_bytes(ms_vmm_t* h, int32_t region_id);
int ms_vmm_kv_region_free(ms_vmm_t* h, int32_t region_id, void* stream);
int ms_vmm_kv_regions_free_batch(ms_vmm_t* h, const int32_t* region_ids, size_t count, void* stream);
int ms_vmm_kv_region_set_evictable(
    ms_vmm_t* h, int32_t region_id, int evictable, size_t valid_bytes, void* compute_stream);
int ms_vmm_kv_region_swap_out_async(ms_vmm_t* h, int32_t region_id, size_t valid_bytes, void* compute_stream);
int ms_vmm_kv_region_swap_in_async(ms_vmm_t* h, int32_t region_id, void* target_stream);
int ms_vmm_kv_region_is_swapped(ms_vmm_t* h, int32_t region_id);
int ms_vmm_kv_session_any_swapped(ms_vmm_t* h, uint64_t session_id);
size_t ms_vmm_kv_region_swapped_bytes(ms_vmm_t* h, int32_t region_id);
int ms_vmm_kv_region_host_swap_view(ms_vmm_t* h, int32_t region_id, uint64_t* out_host_ptr, size_t* out_valid_bytes);
int ms_vmm_kv_flush_swaps(ms_vmm_t* h);

int ms_vmm_expert_register(
    ms_vmm_t* h, int num_layers, size_t layer_stride_mib, void* host_pinned_base, size_t host_bytes);
int ms_vmm_expert_register_variable(
    ms_vmm_t* h, int num_layers, const size_t* layer_strides_mib, void* host_pinned_base, size_t host_bytes);
uint64_t ms_vmm_expert_layer_va(ms_vmm_t* h, int expert_id, int layer_idx);
size_t ms_vmm_expert_layer_stride_bytes(ms_vmm_t* h, int expert_id);
size_t ms_vmm_expert_layer_stride_bytes_at(ms_vmm_t* h, int expert_id, int layer_idx);
int ms_vmm_expert_set_pinned(ms_vmm_t* h, int expert_id, int pinned);
int ms_vmm_expert_set_host_mirror(ms_vmm_t* h, int expert_id, void* host_pinned_base, size_t host_bytes);
int ms_vmm_expert_set_layer_used_bytes(ms_vmm_t* h, int expert_id, int layer_idx, size_t used_bytes);
int ms_vmm_expert_load_layers_sync(ms_vmm_t* h, int expert_id, int start_layer, int end_layer_exclusive);
int ms_vmm_expert_prefetch_async(ms_vmm_t* h, int expert_id, int start_layer, int end_layer_exclusive);
int ms_vmm_expert_wait_layer(ms_vmm_t* h, int expert_id, int layer_idx, void* compute_stream);
int ms_vmm_expert_sync_h2d(ms_vmm_t* h, int expert_id);
size_t ms_vmm_coalesce_fine_to_super(ms_vmm_t* h, size_t max_super);
uint64_t ms_vmm_fine_to_super_coalesces(ms_vmm_t* h);
size_t ms_vmm_release_free_overflow(ms_vmm_t* h, size_t target_bytes);
int ms_vmm_expert_evict_range(ms_vmm_t* h, int expert_id, int start_layer, int end_layer_exclusive, void* stream);
int ms_vmm_expert_is_resident(ms_vmm_t* h, int expert_id, int layer_idx);
int ms_vmm_expert_resident_count(ms_vmm_t* h, int expert_id);
size_t ms_vmm_ensure_expert_headroom(
    ms_vmm_t* h, int expert_id, size_t needed_bytes,
    const uint64_t* exclude_session_ids, size_t num_excludes, void* stream);

// Direct CUDA driver HtoD / DtoH copy helpers for raw VMM VA verification
int ms_cuda_memcpy_htod(int device, uint64_t dst_va, const void* src_host, size_t nbytes);
int ms_cuda_memcpy_dtoh(int device, void* dst_host, uint64_t src_va, size_t nbytes);

// --- PyTorch `CUDAPluggableAllocator` Entrypoints ---
void* tripool_alloc(ssize_t size, int device, void* stream);
void tripool_free(void* ptr, ssize_t size, int device, void* stream);

// --- NumaMemfdMirror C API ---
ms_mirror_t* ms_mirror_create(
    size_t nbytes, int numa_node, const char* name, const void* populate_data, size_t populate_len);
ms_mirror_t* ms_mirror_attach_proc_fd(int owner_pid, int owner_fd, size_t nbytes, int numa_node);
void ms_mirror_destroy(ms_mirror_t* m);
void ms_mirror_close(ms_mirror_t* m);
int ms_mirror_info(const ms_mirror_t* m, MsMirrorInfoC* out);
int ms_mirror_pin_cuda_ex(ms_mirror_t* m, int simulated);
void ms_mirror_unpin_cuda(ms_mirror_t* m);
double ms_mirror_stream_h2d_gbps(
    ms_mirror_t* m, uint64_t dst_dev_ptr, size_t dst_nbytes, size_t chunk_bytes, void* cuda_stream);
int ms_mirror_write(ms_mirror_t* m, size_t offset, const void* src, size_t len);
int ms_mirror_read(const ms_mirror_t* m, size_t offset, void* dst, size_t len);

// --- HalfNodeH2DPacer C API ---
ms_pacer_t* ms_pacer_create(
    const int* gpu_ids, const int* group_ids, size_t count, int max_concurrent_per_half, const char* lock_dir);
void ms_pacer_destroy(ms_pacer_t* p);
double ms_pacer_predicted_wait_ms(const ms_pacer_t* p, int gpu_id, double now_ms);
double ms_pacer_reserve_slot(ms_pacer_t* p, int gpu_id, double duration_ms, double now_ms);
void ms_pacer_reset_slots(ms_pacer_t* p);
void ms_pacer_acquire_thread(ms_pacer_t* p, int gpu_id);
void ms_pacer_release_thread(ms_pacer_t* p, int gpu_id);
int ms_pacer_acquire_process_flock(ms_pacer_t* p, int gpu_id, int* out_group_id);
void ms_pacer_release_process_flock(int fd);

// --- PeerByteTransport (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`) C API ---
int ms_nccl_generate_uid(const char* hint_lib_path, uint8_t out_uid_128[128]);
ms_transport_t* ms_nccl_create(
    int rank, int world_size, const uint8_t uid_128[128], int device_index, const char* hint_lib_path);
ms_transport_t* ms_tcp_create(int rank, int world_size, const char* bind_host);
int ms_tcp_bound_port(const ms_transport_t* t);
int ms_tcp_set_peer(ms_transport_t* t, int peer_rank, const char* host, int port);

ms_mem_bus_t* ms_mem_bus_create(int world_size);
void ms_mem_bus_destroy(ms_mem_bus_t* b);
ms_transport_t* ms_mem_bus_endpoint(ms_mem_bus_t* b, int rank);
int ms_mem_bus_put_shm(ms_mem_bus_t* b, const char* name, const void* data, size_t nbytes);
size_t ms_mem_bus_pop_shm_size(ms_mem_bus_t* b, const char* name, uint8_t** out_buf);

double ms_transport_send(
    ms_transport_t* t, const void* src_ptr, size_t nbytes, int dst_rank, void* cuda_stream, int sync_stream);
int ms_transport_recv(
    ms_transport_t* t, void* dst_ptr, size_t nbytes, int src_rank, void* cuda_stream, int sync_stream,
    size_t* out_actual_bytes, double* out_elapsed_ms);
int ms_transport_wait_event(ms_transport_t* t, void* cu_event, void* cuda_stream);
int ms_transport_record_event(ms_transport_t* t, void* cu_event, void* cuda_stream);
int ms_transport_sync_stream(ms_transport_t* t, void* cuda_stream);
void ms_transport_close(ms_transport_t* t);
void ms_transport_destroy(ms_transport_t* t);

// --- PreemptEdfController C API ---
ms_edf_t* ms_edf_create(
    int num_layers, double tpot_slo_ms, double guard_ms,
    double init_layer_ms, double init_ar_step_ms, int max_microbatch_cap);
void ms_edf_destroy(ms_edf_t* e);
void ms_edf_set_state(
    ms_edf_t* e, double tpot_slo_ms, double guard_ms,
    double ema_layer_ms, double ema_ar_step_ms, int max_microbatch_cap);
void ms_edf_get_emas(const ms_edf_t* e, double* out_ema_layer_ms, double* out_ema_ar_step_ms);
int ms_edf_adaptive_chunk_layers(const ms_edf_t* e, double override_tpot_slo_ms);
int ms_edf_adaptive_chunk_layers_for_width(const ms_edf_t* e, double override_tpot_slo_ms, int active_batch_width);
double ms_edf_record_layer(ms_edf_t* e, double layer_dt_ms);
double ms_edf_record_ar_batch(ms_edf_t* e, double batch_dt_ms);
double ms_edf_record_ar_batch_width(ms_edf_t* e, double batch_dt_ms, int batch_width);
double ms_edf_predicted_ar_step_ms(const ms_edf_t* e, int batch_width);
int ms_edf_should_yield(const ms_edf_t* e, double now_s, double earliest_deadline_s, double next_unit_ms);
int ms_edf_should_yield_for_width(
    const ms_edf_t* e, double now_s, double earliest_deadline_s, double next_unit_ms, int active_batch_width);
int ms_edf_select_microbatch(
    const ms_edf_t* e, double now_s, const double* deadlines_s, size_t num_tasks, int force_all_urgent,
    size_t* out_due_indices, size_t* out_due_count, size_t* out_deferred_indices, size_t* out_deferred_count);

// --- Unified Deep JSON RPC Entrypoints (Control, Router, MorphControlEngine, GpuWaitQueueScheduler) ---
// Stateless control-plane RPC (`policy.*`, `topology.*`, `budget.*`, `ctrl.*`, `atlas.estimate`).
char* ms_control_rpc_json(const char* op, const char* req_json);

ms_router_t* ms_router_create(const char* topology_json, ms_pacer_t* opt_pacer, const char* opts_json);
void ms_router_destroy(ms_router_t* r);
char* ms_router_op_json(ms_router_t* r, const char* op, const char* req_json);

ms_ctrl_t* ms_ctrl_create(const char* policy_json, const char* topology_json, ms_router_t* opt_router);
void ms_ctrl_destroy(ms_ctrl_t* c);
char* ms_ctrl_op_json(ms_ctrl_t* c, const char* op, const char* req_json);

ms_gpu_queue_t* ms_gpu_queue_create(const char* policy_json);
void ms_gpu_queue_destroy(ms_gpu_queue_t* q);
char* ms_gpu_queue_op_json(ms_gpu_queue_t* q, const char* op, const char* req_json);

#ifdef __cplusplus
}  // extern "C"
#endif
