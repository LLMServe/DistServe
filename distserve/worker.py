"""
Adapted from https://github.com/vllm/worker/worker.py
"""
import os
from pathlib import Path
import time
from typing import List, Tuple, Optional
import socket

import ray
import torch
import torch.distributed

from distserve.config import ModelConfig, CacheConfig, ParallelConfig
from distserve.request import Request, BatchedRequests
from distserve.utils import cudaMemoryIpcHandle, Stage
from distserve.models import get_model_op
from distserve.utils import set_random_seed
from distserve.logger import init_logger
from distserve.downloader import download_and_convert_weights
from distserve.downloader.downloader import DISTSERVE_CACHE, repo_folder_name

logger = init_logger(__name__)


# If we call `torch.ops.swapping_ops.swap` in `ParaWorker.swap_blocks()` directly,
# it will result in a "cannot pickle" error. Don't know why
def call_swapping_op(
    source_block_ids: List[int],
    target_block_ids: List[int],
    is_swap_in: bool,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_swap: torch.Tensor,
    v_swap: torch.Tensor,
):
    """Call the swapping operation."""
    # The swapping operation is a custom C++ operator that swaps the blocks
    # between the CPU and GPU. The operator is defined in
    # FastServe/fastserve/swapping_ops.cpp.
    torch.ops.swapping_ops.swap(
        source_block_ids,
        target_block_ids,
        is_swap_in,
        k_cache,
        v_cache,
        k_swap,
        v_swap,
    )


def _memory_snapshot():
    with open("/proc/meminfo") as info:
        kib = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in info)
               if k in ("MemAvailable", "MemFree", "Cached", "Shmem")}
    return " ".join(f"{k}={v // 1024}MiB" for k, v in kib.items())


def converted_weights(model):
    return Path(DISTSERVE_CACHE) / repo_folder_name(repo_id=model)


def release_weight_pages(directory, phase):
    """Ask Linux to reclaim clean pages of this model's converted weights only."""
    directory = Path(directory)
    if not (directory / "done").is_file():
        return
    before = _memory_snapshot()
    advised = 0
    try:
        for weight in directory.glob("*.pt"):
            if weight.is_symlink() or not weight.is_file():
                continue
            with weight.open("rb") as handle:
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            advised += 1
    except OSError as exc:
        # Some storage drivers reject fadvise. The weight data remains usable.
        logger.warning(f"Weight page cache advice failed in {directory}: {exc}")
    logger.info(f"Weight page cache {phase} files_advised={advised} before [{before}] "
                f"after [{_memory_snapshot()}]")


def kv_budget(initial, free, estimate, utilization, block_bytes):
    # Leave space for the native attention/FFN workspace and Ray on shared RAM.
    # 35% (at most 4 GiB) is a reserve floor, not an additional deduction.
    reserve = max(initial * (1 - utilization), min(initial * 0.35, 4 * 1024**3))
    budget = min(initial - estimate, free) - reserve
    return max(0, int(budget // block_bytes)), int(reserve)

@ray.remote(num_cpus=0, num_gpus=1)
class ParaWorker:
    """A worker class that executes (a partition of) the model on a GPU.

    Each worker is associated with a single GPU. The worker is responsible for
    maintaining the KV cache, the KV swap and executing the model on the GPU.
    In case of distributed inference, each worker is assigned a partition of
    the model.

    """

    def __init__(
        self,
        worker_id: int,
        stage: Stage,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        parallel_config: ParallelConfig = ParallelConfig(),
        tensor_parallel_id: List[int] = None,   # Although the type is list[int], it is actually a NCCL unique ID
        pipeline_parallel_id: List[int] = None, # Same as above
    ) -> None:
        self.worker_id = worker_id
        self.stage = stage
        self.model = None
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.cache_config = cache_config
        self.tensor_parallel_id = tensor_parallel_id
        self.pipeline_parallel_id = pipeline_parallel_id
        self.gpu_id = ray.get_gpu_ids()[0]
        
        self.device = torch.device(f"cuda:0")
        torch.cuda.set_device(self.device)
        
        # K/V cache on GPU
        self.k_cache = None
        self.v_cache = None
        # K/V swap on CPU
        self.k_swap = None
        self.v_swap = None
        # CUDA streams for swapping in and out
        self.swap_in_stream = torch.cuda.Stream()
        self.swap_out_stream = torch.cuda.Stream()
        # The swap_event_table, refer to block_manager.py for more details
        self.swap_event_table = {}
        # The latest swap event in each stream
        # Used when we need to wait for all swap events to finish
        self.latest_swap_in_event = None
        self.latest_swap_out_event = None
        # Statistics
        self.execution_time = 0.0
        self.blocked_swapping_time = 0.0
        self._next_memory_log = 0.0
        self._peak_batch_tokens = 0
        # Init Resource Profiling
        self.release_pages = (
            self.cache_config.release_weight_pages and not self.model_config.use_dummy_weights
            and any(tag in torch.cuda.get_device_name(self.device).lower()
                    for tag in ("orin", "tegra", "xavier", "jetson"))
        )
        if self.release_pages:
            release_weight_pages(converted_weights(self.model_config.model), "before load")
        self.init_resources = self.resource_inspect()

    def ready(self):
        """
        Ray functions queue inside one single actor to be executed in order.
        If ready is called, the actor is ready.
        """
        logger.info(f"Worker {self.stage}.#{self.worker_id} created on host {socket.gethostname()} and gpu #{self.gpu_id}")
        pass

    # 检视当前worker的资源情况，方便后续init_kvcache
    def resource_inspect(self):
        node_id = ray.get_runtime_context().get_node_id()
        # Sample both sides of model loading in the same CUDA context.
        device_name = torch.cuda.get_device_name(self.device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        total_memory = total_bytes / (1024 ** 2)
        free_memory = free_bytes / (1024 ** 2)
        used_memory = total_memory - free_memory
        return {
            "GPU_Name": device_name,
            "Total_VRAM": total_memory,
            "Used_VRAM": used_memory,
            "Free_VRAM": free_memory,
            "NodeID": node_id,
            "Rank": self.parallel_config.pipeline_parallel_rank,
            # "Num_Layers": self.parallel_config.pipeline_distribution[self.parallel_config.pipeline_parallel_rank]
        }

    def init_model(self):
        # Initialize the model.
        set_random_seed(self.model_config.seed)
        self.model = get_model_op(
            self.model_config, self.parallel_config, self.cache_config
        )
        self.model.init_communicator(self.tensor_parallel_id, self.pipeline_parallel_id)
        torch.cuda.synchronize()
        if self.model_config.use_dummy_weights:
            self.model.init_dummy_weights()
        else:
            path = download_and_convert_weights(self.model_config)
            self.model.load_weight(path)
        torch.cuda.synchronize()
        if self.release_pages:
            release_weight_pages(path, "after load")
        logger.info(f"(worker {self.stage}.#{self.worker_id}) model {self.model_config.model} loaded")

    def init_kvcache_and_swap(self, num_gpu_blocks, num_cpu_blocks):
        """
        Allocate the K/V cache and swap.
        
        Return K/V cache's memory handle
        """
        # kv shape is [num_gpu_blocks, num_layers, num_local_heads, block_size, head_dim]
        # profile the GPU to get num_gpu_blocks
        kv_cache_shape = (
            num_gpu_blocks,
            self.model_config.get_num_layers(self.parallel_config),
            self.model_config.get_num_heads(self.parallel_config),
            self.cache_config.block_size,
            self.model_config.get_head_size(),
        )
        self.k_cache = torch.empty(
            kv_cache_shape, dtype=self.model_config.get_torch_dtype(), device="cuda"
        )
        self.v_cache = torch.empty(
            kv_cache_shape, dtype=self.model_config.get_torch_dtype(), device="cuda"
        )
        # kv swap is [num_cpu_blocks, num_layers, num_local_heads, block_size, head_dim]
        # We pin memory here in order to leverage cudaMemcpyAsync when swapping
        kv_swap_shape = (num_cpu_blocks,) + kv_cache_shape[1:]
        self.k_swap = torch.empty(
            kv_swap_shape, dtype=self.model_config.get_torch_dtype(), device="cpu", pin_memory=True
        )
        self.v_swap = torch.empty(
            kv_swap_shape, dtype=self.model_config.get_torch_dtype(), device="cpu", pin_memory=True
        )
        torch.cuda.synchronize()

    def _get_block_size_in_bytes(
        self,
        block_size: int,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
    ) -> int:
        # the shape of one slot in k/v cache is [num_layers, num_local_heads, block_size, head_dim]
        num_layers = model_config.get_num_layers(parallel_config)
        num_heads = model_config.get_num_heads(parallel_config)
        head_dim = model_config.get_head_size()

        key_cache_size = num_layers * num_heads * block_size * head_dim
        total = key_cache_size * 2
        dtype_size = model_config.get_dtype_size()
        return total * dtype_size

    @torch.inference_mode()
    def _profile_num_available_blocks(
        self,
        block_size: int,
        gpu_memory_utilization: float,
        cpu_swap_space: int,
    ) -> dict:
        # The model estimate excludes CUDA contexts, native weights and Ray buffers.
        # Account for the observed drop as well, without subtracting weights twice.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        initial = int(self.init_resources["Free_VRAM"] * (1024 ** 2))
        free, _ = torch.cuda.mem_get_info(self.device)
        estimate = self.model_config.get_model_size_in_bytes(self.parallel_config)
        block_bytes = self._get_block_size_in_bytes(block_size, self.model_config, self.parallel_config)
        blocks, reserve = kv_budget(initial, free, estimate, gpu_memory_utilization, block_bytes)
        set_random_seed(self.model_config.seed)
        return {
            "node_id": ray.get_runtime_context().get_node_id(),
            "num_gpu_blocks": blocks,
            "num_cpu_blocks": 1,
            "available_vram": initial,
            "free_after_load": free,
            "reserve": reserve,
            "model_vram": estimate,
            "kvcache_vram": blocks * block_bytes,
            "num_layers": self.model_config.get_num_layers(self.parallel_config),
        }

    def _log_memory(self, tokens):
        self._peak_batch_tokens = max(tokens, self._peak_batch_tokens)
        now = time.monotonic()
        if now < self._next_memory_log:
            return
        self._next_memory_log = now + 30
        free, _ = torch.cuda.mem_get_info(self.device)
        with open("/proc/self/status") as status:
            rss_kib = next(int(line.split()[1]) for line in status if line.startswith("VmRSS:"))
        logger.info(
            f"Worker memory pp={self.parallel_config.pipeline_parallel_rank} "
            f"free={free / 2**20:.0f} MiB "
            f"torch_allocated={torch.cuda.memory_allocated(self.device) / 2**20:.0f} MiB "
            f"torch_reserved={torch.cuda.memory_reserved(self.device) / 2**20:.0f} MiB "
            f"rss={rss_kib / 1024:.0f} MiB peak_batch_tokens={self._peak_batch_tokens} "
            f"{_memory_snapshot()}"
        )

    def step(
        self,
        request_ids: List[int],
        input_tokens_batched,
        first_token_indexes,
        block_table,
        intermed = None,
    ) -> Tuple[List[int], Optional[torch.Tensor]]:
        """Run one step of inference on the batch of requests."""

        start = time.time()
        # Check whether synchronization is necessary
        for request_id in request_ids:
            if request_id in self.swap_event_table:
                # We let the current stream wait for the swap event
                # This is non-blocking (It just stop the current stream instead
                # of chocking the CPU)
                self.swap_event_table[request_id].wait(torch.cuda.current_stream())
                self.swap_event_table.pop(request_id, None)
        self.blocked_swapping_time += time.time() - start

        # Ray carries host tensors only. Keep the CUDA inputs local to this call.
        tokens = sum(map(len, input_tokens_batched))
        dtype = self.model_config.get_torch_dtype()
        if self.parallel_config.is_first_stage() or not tokens:
            intermed_input = torch.empty(0, dtype=dtype, device=self.device)
        else:
            intermed_input = intermed[1].to(self.device)
        intermed_output = torch.empty(
            (tokens, self.model_config.get_hidden_size()), dtype=dtype, device=self.device
        )
        # run forward
        generated_tokens_ids = self.model.forward(
            input_tokens_batched,
            first_token_indexes,
            self.k_cache,
            self.v_cache,
            block_table,
            intermed_input,
            intermed_output,
        )
        self.execution_time += time.time() - start
        # print(f"Worker {self.stage}.#{self.worker_id} Step end")

        # The driver consumes only token IDs. Never serialize the last stage's scratch.
        outgoing = None if self.parallel_config.is_last_stage() else intermed_output.cpu()
        del intermed_input, intermed_output
        self._log_memory(tokens)
        return generated_tokens_ids, outgoing
    
    def send_kvcache(
        self,
        source_block_indexes: List[int],
        layer_bound: Tuple[int, int],
        head_bound: Tuple[int, int]
    ):
        # A single CPU storage per chunk keeps Ray from reconstructing a list
        # of CUDA tensors on the destination before receive_kvcache can run.
        layers, heads = slice(*layer_bound), slice(*head_bound)
        shape = self.k_cache[0, layers, heads].shape
        packed = torch.empty((2, len(source_block_indexes), *shape),
                             device="cpu", dtype=self.k_cache.dtype)
        for i, block in enumerate(source_block_indexes):
            packed[0, i].copy_(self.k_cache[block, layers, heads])
            packed[1, i].copy_(self.v_cache[block, layers, heads])
        return packed

    def receive_kvcache(
        self,
        target_block_indexes: List[int],
        layer_bound: Tuple[int, int],
        head_bound: Tuple[int, int],
        remote_context_kvcache
    ):
        layers, heads = slice(*layer_bound), slice(*head_bound)
        for i, block in enumerate(target_block_indexes):
            self.k_cache[block, layers, heads].copy_(remote_context_kvcache[0, i])
            self.v_cache[block, layers, heads].copy_(remote_context_kvcache[1, i])
        return True

    def swap_blocks(
        self,
        request_ids: List[int],
        source_block_ids: List[int],
        target_block_ids: List[int],
        is_swap_in: bool,
    ):
        """Swap some blocks between CPU and GPU
        If is_swap_in, then move blocks from CPU to GPU, i.e. CPU block
        #source_block_ids[0] will be copied to GPU block #target_block_ids[0]
        and so on. Similar for is_swap_in = False
        """

        # print(f"Swap {source_block_ids} ({'CPU' if is_swap_in else 'GPU'}) to {target_block_ids} ({'GPU' if is_swap_in else 'CPU'})")
        stream = self.swap_in_stream if is_swap_in else self.swap_out_stream

        # Record event
        event = torch.cuda.Event()
        event.record(stream)

        # Save that event
        for request_id in request_ids:
            if request_id in self.swap_event_table:
                # If we've issued another swapping operation before, we shall wait it
                # Pay attention to the difference between wait() and synchronize()
                self.swap_event_table[request_id].wait(stream)
            self.swap_event_table[request_id] = event
        if is_swap_in:
            self.latest_swap_in_event = event
        else:
            self.latest_swap_out_event = event

        # Swap
        with torch.cuda.stream(stream):
            # torch.ops.swapping_ops.swap(
            #     source_block_ids,
            #     target_block_ids,
            #     is_swap_in,
            #     self.k_cache,
            #     self.v_cache,
            #     self.k_swap,
            #     self.v_swap,
            # )
            call_swapping_op(
                source_block_ids,
                target_block_ids,
                is_swap_in,
                self.k_cache,
                self.v_cache,
                self.k_swap,
                self.v_swap,
            )

    def clear_request_resource(self, request_id: int):
        """Clear the resources associated with the request."""
        """This is called by LLMEngine when a request is finished or aborted"""
        # Clear the swap event table
        self.swap_event_table.pop(request_id, None)

    def clear_request_resource_batched(self, requests: List[Request]):
        """Clear the resources associated with the requests."""
        for request in requests:
            self.clear_request_resource(request.request_id)

    def wait_for_all_swap_in(self):
        """Wait for all swap in to finish"""
        if self.latest_swap_in_event is not None:
            self.latest_swap_in_event.synchronize()
            self.latest_swap_in_event = None

    def wait_for_all_swap_out(self):
        """Wait for all swap out to finish"""
        if self.latest_swap_out_event is not None:
            self.latest_swap_out_event.synchronize()
            self.latest_swap_out_event = None

    def get_parallel_config(self):
        return self.parallel_config
