import time, copy
from typing import Callable, Optional, List, Dict, Tuple
from abc import ABC, abstractmethod
import asyncio

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy, NodeAffinitySchedulingStrategy
from ray.util.placement_group import PlacementGroup

import torch

from distserve.logger import init_logger
from distserve.config import (
    ModelConfig,
    ParallelConfig,
    CacheConfig,
)
from distserve.request import (
    Request, 
    BatchedRequests,
    MigratingRequest
)
from distserve.utils import Counter, cudaMemoryIpcHandle, Stage
from distserve.lifetime import LifetimeEvent, LifetimeEventType
from distserve.tokenizer import get_tokenizer
from distserve.block_manager import BlockManager
from distserve.worker import ParaWorker
from distserve.context_stage_scheduler import ContextStageSchedConfig, ContextStageScheduler, get_context_stage_scheduler
from distserve.decoding_stage_scheduler import DecodingStageSchedConfig, DecodingStageScheduler, get_decoding_stage_scheduler

logger = init_logger(__name__)

# Sleep for this many seconds when there is no request in ContextStageLLMEngine.step()
# We need to sleep for a while because the whole program is a asyncio-based,
# event driven, single thread program. We save some CPU time for other coroutines.
SLEEP_WHEN_CONTEXT_NO_REQUEST = 0.003

# Sleep for this many seconds when there is no request in DecodingStageLLMEngine.step()
SLEEP_WHEN_DECODING_NO_REQUEST = 0.003

# Sleep for this many seconds in each event loop, useful for debugging
SLEEP_IN_EACH_EVENT_LOOP = 0

# Print engine status every this many seconds
PRINT_STATUS_INTERVAL = 30

class StepOutput:
    """The output of request in one step of inference.
    It contains the information of corresponding request and the generated tokens until this step.
    """

    def __init__(self, request: Request, new_token: str, new_token_id: int):
        self.request = request
        self.request_id = request.request_id
        self.prompt = request.prompt
        self.new_token = new_token
        self.new_token_id = new_token_id
        self.is_finished = request.is_finished

    def __repr__(self) -> str:
        return (
            f"StepOutput(request_id={self.request_id}, "
            f"new_token={self.new_token}, "
            f"new_token_id={self.new_token_id}, "
            f"is_finished={self.is_finished})"
        )

    
class SingleStageLLMEngine(ABC):
    """
    SingleStageLLMEngine: An LLMEngine that runs either the context stage or the decoding stage.
    
    This class is the base class for ContextStageLLMEngine and DecodingStageLLMEngine.
    """
    @abstractmethod
    def _get_scheduler(self) -> ContextStageScheduler | DecodingStageScheduler:
        raise NotImplementedError()
    
    def _free_request_resources(self, request_id: int) -> None:
        self.block_manager.free_blocks(request_id)
        self._remote_call_all_workers_async("clear_request_resource", request_id)
    
    def __init__(
        self,
        stage: Stage,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        cache_config: CacheConfig,
        sched_config: ContextStageSchedConfig | DecodingStageSchedConfig,
        deployment,
        engine_on_new_step_output_callback: Callable[[int, StepOutput], None],   # The LLMEngine's callback function when a new StepOutput of a particular request is generated
        engine_on_new_lifetime_event_callback: Optional[Callable[[int, LifetimeEvent, bool], None]] = None,   # The LLMEngine's callback function when a new LifetimeEvent of a particular request is generated
    ):
        self.stage = stage
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.cache_config = cache_config
        self.sched_config = sched_config
        self.engine_on_new_step_output_callback = engine_on_new_step_output_callback
        self.engine_on_new_lifetime_event_callback = engine_on_new_lifetime_event_callback

        self.tokenizer = get_tokenizer(
            model_config.tokenizer,
            tokenizer_mode=model_config.tokenizer_mode,
            trust_remote_code=model_config.trust_remote_code,
        )

        self.deployment = deployment
        
        # workers[i][j] is the j-th tensor-parallel worker in pipeline stage i
        self.workers = []
    
    async def initialize(self):
        """Initialize workers, load models and initialize k/v cache
        
        We seperate this function from __init__ because we want to run it in an async way
        to enable parallel initialization between Engines.
        """
        logger.info(f"Initializing {self.stage.name} workers")
        await self._init_workers()
        
        logger.info(f"Initializing {self.stage.name} models")
        await self._init_model()
        
        logger.info(f"Initializing {self.stage.name} kvcaches")
        self.num_gpu_blocks, self.num_cpu_blocks = await self._init_kvcache()

        self.block_manager = BlockManager(
            self.stage,
            self.num_gpu_blocks,
            self.num_cpu_blocks,
            self.model_config,
            self.parallel_config,
            self.cache_config,
            self._remote_call_all_workers_async,
        )
        
        self.scheduler: ContextStageScheduler | DecodingStageScheduler = self._get_scheduler()

        logger.info(f"Scheduler: {self.scheduler}")
        logger.info(f"Block manager: {self.block_manager}")


    async def _init_workers(self):
        """
        for each pipeline stage, create tensor_parallel_size workers
        each worker will be assigned a GPU
        the worker will be placed in the corresponding placement group
        """
        logger.info("Initializing workers")

        pp_id = copy.deepcopy(torch.ops.nccl_ops.generate_nccl_id())
        init_handlers = []
        for i in range(self.parallel_config.pipeline_parallel_size):
            workers = []
            tp_id = copy.deepcopy(torch.ops.nccl_ops.generate_nccl_id())
            for j in range(self.parallel_config.tensor_parallel_size):
                tmp_parallel_config = copy.deepcopy(self.parallel_config)
                tmp_parallel_config.pipeline_parallel_rank = i
                tmp_parallel_config.tensor_parallel_rank = j
                worker = ParaWorker.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id=self.deployment[i*self.parallel_config.tensor_parallel_size+j],
                        soft=False
                    )
                ).remote(
                    worker_id=(i*self.parallel_config.tensor_parallel_size+j),
                    stage=self.stage,
                    model_config=self.model_config,
                    cache_config=self.cache_config,
                    parallel_config=tmp_parallel_config,
                    pipeline_parallel_id=pp_id,
                    tensor_parallel_id=tp_id,
                )
                workers.append(worker)
                init_handlers.append(worker.ready.remote())
            self.workers.append(workers)
            
        await asyncio.wait(init_handlers)

    async def _init_model(self):
        """
        init model by call init_model() on all workers
        """
        handlers = self._remote_call_all_workers_async("init_model")
        await asyncio.wait(handlers)

    async def _init_kvcache(self):
        """
        Profile available blocks and initialize k/v cache on all workers
        """
        logger.info("Profiling available blocks")
        futures = self._remote_call_all_workers_async(
            "_profile_num_available_blocks",
            self.cache_config.block_size,
            self.cache_config.gpu_memory_utilization,
            self.cache_config.cpu_swap_space,
        )
        outlogs = "[GPU Profiles] \n"
        gpu_blocks = []
        for future in futures:
            result = ray.get(future)
            # node_name = self.device_map[result['node_id']]
            gpu_block = result['num_gpu_blocks']
            available_vram = result['available_vram']
            model_vram = result['model_vram']
            kvcache_vram = result['kvcache_vram']
            gpu_blocks.append(gpu_block)
            outlogs += f"Node {result['node_id']}: \n"
            outlogs += f"\t Block Available: {gpu_block} \n"
            outlogs += f"\t VRAM Available: {((available_vram) / (1024**3)):.2f} GiB \n"
            outlogs += f"\t VRAM Utilization Constraint: {self.cache_config.gpu_memory_utilization * 100}% \n"
            outlogs += f"\t Estimated model size: {((model_vram) / (1024**3)):.2f} GiB \n"
            outlogs += f"\t Free after load: {result['free_after_load'] / 2**30:.2f} GiB \n"
            outlogs += f"\t Runtime reserve: {result['reserve'] / 2**30:.2f} GiB \n"
            outlogs += f"\t KV cache budget: {((kvcache_vram) / (1024**3)):.2f} GiB \n"
        print(outlogs)
        num_gpu_blocks = min(gpu_blocks)
        if num_gpu_blocks < 1:
            raise RuntimeError("No KV blocks fit after loading weights and reserving runtime memory. "
                               "Check the per-worker memory report and layer distribution.")
        
        # if self.stage == Stage.PREFILL:
        #     # Do not set to 0 to avoid division by 0
        #     logger.info(f"The engine performs prefill stage, setting num_cpu_blocks to 1")
        num_cpu_blocks = 1
        logger.info(f"Profiling result: num_gpu_blocks: {num_gpu_blocks}, num_cpu_blocks: {num_cpu_blocks}")
        
        logger.info("Allocating kv cache")
        await asyncio.gather(*self._remote_call_all_workers_async(
            "init_kvcache_and_swap", num_gpu_blocks, num_cpu_blocks
        ))
        
        return num_gpu_blocks, num_cpu_blocks

    def _remote_call_all_workers_async(self, func_name: str, *args):
        """
        call func_name asynchronously on all workers, return the futures immediately
        """
        handlers = []
        for stage in self.workers:
            for worker in stage:
                handlers.append(getattr(worker, func_name).remote(*args))
        return handlers
    
    # def remote_forward_async(self, *args):
    #     """
    #     call all worker's forward asynchronously and transmit intermediate results between workers
    #     """
        
    #     intermed = [(None, None)]
    #     current_layer_input = torch.empty(0, dtype=self.model_config.get_torch_dtype(), device="cuda")
    #     num_layer_per_stage = self.model_config.get_num_layers() // self.parallel_config.pipeline_parallel_size
    #     intermed_in = None

    #     for pp_id, stage in enumerate(self.workers):
    #         for layer_id in range(num_layer_per_stage):

    #             if layer_id == 0 and pp_id == 0:
    #                 intermeds = []
    #                 for worker in stage:
    #                     intermed_t = worker.step.remote(*args, current_layer_input, layer_id, 0, intermed)
    #                     intermeds.append(intermed_t)
    #                 current_layer_input = intermeds
    #                 intermed_in = intermeds

    #             for j in [1,2,3]:
    #                 intermeds = []
    #                 for idx, worker in enumerate(stage):
    #                     if j == 1:
    #                         intermed_t = worker.step.remote(*args, current_layer_input[idx], layer_id, j, [intermed_in[idx]])
    #                     else:
    #                         intermed_t = worker.step.remote(*args, current_layer_input[idx], layer_id, j, intermed_in)
    #                     intermeds.append(intermed_t)
    #                 intermed_in = intermeds
            
    #             current_layer_input = intermed_in
        
    #     # 最后计算Layernorm / RMSNorm 及 Sampling
    #     intermeds = []
    #     for idx, worker in enumerate(stage):
    #         intermed_t = worker.step.remote(*args, current_layer_input[idx], layer_id, -1, [intermed_in[idx]])
    #         intermeds.append(intermed_t)

    #     return intermeds[0]

    def remote_forward_async(self, *args):
        """
        call all worker's forward asynchronously and transmit intermediate results between workers
        """
        intermed = None
        for stage in self.workers:
            for worker in stage:
                intermed = worker.step.remote(*args, intermed)
        return intermed

    def abort_request(self, request_id: int):
        """
        abort_request: Abort one request and free its resources
        """
        # Currently there may be some race conditions here,
        # so we just do nothing
        # TODO. Implement request abortion
        logger.warn(f"Request abortion is not implemented yet")
        return
        self.scheduler.abort_request(request_id)
        self._free_request_resources(request_id)
    
    @abstractmethod
    async def start_event_loop(self):
        raise NotImplementedError()
    
    @abstractmethod
    async def print_engine_status(self):
        raise NotImplementedError()
        
    
class ContextStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> ContextStageScheduler:
        return get_context_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager
        )
    
    def __init__(
        self,
        bridge_queue: asyncio.Queue[MigratingRequest],
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        cache_config: CacheConfig,
        sched_config: ContextStageSchedConfig,
        deployment,
        engine_on_new_step_output_callback: Callable[[int, StepOutput], None],
        engine_on_new_lifetime_event_callback: Callable[[int, LifetimeEvent, bool], None]
    ):
        super().__init__(
            Stage.CONTEXT,
            model_config,
            parallel_config,
            cache_config,
            sched_config,
            deployment,
            engine_on_new_step_output_callback,
            engine_on_new_lifetime_event_callback
        )
        
        # All the batchedrequests that are pushed into the pipeline
        # Note: len(batched_in_pipeline) <= pp_size and batches are appended in FIFO
        self.batches_in_pipeline: List[BatchedRequests] = []
        self.batches_ret_futures = []
        
        self.bridge_queue = bridge_queue
    
    def add_request(self, request: Request):
        self.scheduler.add_request(request)
    
    def _free_request_resources(self, request_id: int):
        super()._free_request_resources(request_id)
        
    async def _step(self):
        """
        Run one step of inference on the batch of requests chosen by the scheduler.
        
        Note: if pipeline parallelism is used, one step only kicks one stage of execution,
        and each request needs #pp steps in total to generate one token.
        
        Note2. Pipeline parallel is not tested yet
        """
        # pick next batch from scheduler
        batched_requests = self.scheduler.get_next_batch_and_pop()
        if len(batched_requests) == 0:
            # Two cases may cause len(batched_requests) == 0:
            # 1. No request in the waiting queue
            # 2. No enough free blocks (e.g. the decoding stage is too slow)
            self.batches_in_pipeline.append(batched_requests)
            self.batches_ret_futures.append(None)
            await asyncio.sleep(SLEEP_WHEN_CONTEXT_NO_REQUEST)
        else:
            logger.info(f"(context) Forwarding with lengths {[len(request.prompt_token_ids) for request in batched_requests.requests]}")
            # allocate blocks as needed
            self.block_manager.allocate_blocks_batched(batched_requests)
            
            # Log down the lifetime event
            for request in batched_requests.requests:
                self.engine_on_new_lifetime_event_callback(
                    request.request_id,
                    LifetimeEvent(LifetimeEventType.ContextBegin)
                )
                
            # push the batch into pipeline
            batched_requests.start_one_iteration(time.time())
            self.batches_in_pipeline.append(batched_requests)
            # remote_calls = self._remote_call_all_workers_async(
            #     "step",
            #     batched_requests.get_request_ids(),
            #     batched_requests.get_input_tokens_batched(),
            #     batched_requests.get_first_token_indexes(),
            #     self.block_manager.get_partial_block_table(
            #         batched_requests.get_request_ids()
            #     ),
            # )
            remote_call = self.remote_forward_async(
                batched_requests.get_request_ids(),
                batched_requests.get_input_tokens_batched(),
                batched_requests.get_first_token_indexes(),
                self.block_manager.get_partial_block_table(
                    batched_requests.get_request_ids()
                ),
            )
            
            pp_size = self.parallel_config.pipeline_parallel_size
            tp_size = self.parallel_config.tensor_parallel_size
            # only the leader of the last stage return valid output, i.e., generated tokens ids
            # self.batches_ret_futures.append(remote_calls[(pp_size - 1) * tp_size])
            self.batches_ret_futures.append(remote_call)

        if len(self.batches_in_pipeline) == self.parallel_config.pipeline_parallel_size:
            # if the pipeline is full, block until the earliest batch returns
            # if pipeline parallelism is not used, i.e., pp = 1, this should always be true
            if self.batches_ret_futures[0] is None:
                # No request in the batch
                self.batches_in_pipeline.pop(0)
                self.batches_ret_futures.pop(0)
            else:
                # generated_tokens_ids = await self.batches_ret_futures[0]
                generated_tokens_ids, _ = await self.batches_ret_futures[0]
                    
                end_time = time.time()
                # LLaMA: add a space to the front for token begins with SPIECE_UNDERLINE("▁")
                if (self.model_config.hf_config.model_type == "llama"):
                    SPIECE_UNDERLINE = "▁"
                    if generated_tokens_ids != [] and (max(generated_tokens_ids) > self.model_config.hf_config.vocab_size or min(generated_tokens_ids) < 0):
                        # print('Warning: generated token id exceeds vocab size', f'generated_tokens_ids: {generated_tokens_ids}')
                        generated_tokens_ids = [max(0, min(x, self.model_config.hf_config.vocab_size - 1)) for x in generated_tokens_ids]
                    _tokenlist = self.tokenizer.convert_ids_to_tokens(generated_tokens_ids)
                    generated_tokens = []
                    for _token in _tokenlist:
                        newstr = self.tokenizer.convert_tokens_to_string([_token,])
                        if (_token.startswith(SPIECE_UNDERLINE)):
                            newstr = " " + newstr
                        generated_tokens.append(newstr)
                else:
                    generated_tokens = [
                        self.tokenizer.decode(gen_token_id, skip_special_tokens=True)
                        for gen_token_id in generated_tokens_ids
                    ]

                finished_batch = self.batches_in_pipeline[0]
                finished_batch.finish_one_iteration(
                    generated_tokens, generated_tokens_ids, end_time
                )
                
                self.scheduler.on_finish_requests(finished_batch)
                
                for request, new_token, new_token_id in zip(
                    finished_batch.requests, generated_tokens, generated_tokens_ids
                ):
                    step_output = StepOutput(request, new_token, new_token_id)
                    self.engine_on_new_lifetime_event_callback(
                        request.request_id,
                        LifetimeEvent(LifetimeEventType.ContextEnd)
                    )
                    self.engine_on_new_step_output_callback(
                        request.request_id,
                        step_output
                    )

                # Cannot free blocks now! The decoding stage may still need them!

                self.batches_in_pipeline.pop(0)
                self.batches_ret_futures.pop(0)
                
                # Inform the user that the request has finished the context stage
                for request in finished_batch.requests:
                    if not request.is_finished:
                        # Push the request into the bridge queue if it is not finished
                        migrating_req = MigratingRequest(
                            request,
                            self.block_manager.get_block_table(request.request_id),
                            self.parallel_config,
                        )
                        self.bridge_queue.put_nowait(migrating_req) # This won't panic because the queue is unbounded
                    else:
                        self._free_request_resources(request.request_id)
    
    def clear_migrated_blocks_callback(self, migrated_request: MigratingRequest):
        """
        Called when the decoding engine finishes migrating the blocks of the request.
        """
        self._free_request_resources(migrated_request.req.request_id)
        self.scheduler.on_request_migrated(migrated_request)
        
    async def start_event_loop(self):
        async def event_loop1():
            while True:
                await self._step()
                await asyncio.sleep(SLEEP_IN_EACH_EVENT_LOOP)
        
        async def event_loop2():
            while True:
                self.print_engine_status()
                await asyncio.sleep(PRINT_STATUS_INTERVAL)

        await asyncio.gather(event_loop1(), event_loop2())
        
    def print_engine_status(self):
        self.scheduler.print_status()
        

class DecodingStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> DecodingStageScheduler:
        return get_decoding_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager,
            self._migrate_blocks
        )
        
    def __init__(
        self,
        bridge_queue: asyncio.Queue[MigratingRequest],
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        cache_config: CacheConfig,
        sched_config: DecodingStageSchedConfig,
        deployment,
        clear_migrated_blocks_callback: Callable[[Request], None],
        engine_on_new_step_output_callback: Callable[[int, StepOutput], None],
        engine_on_new_lifetime_event_callback: Callable[[int, LifetimeEvent, bool], None],
        context_workers: List[List[ParaWorker]]
    ):
        super().__init__(
            Stage.DECODING,
            model_config,
            parallel_config,
            cache_config,
            sched_config,
            deployment,
            engine_on_new_step_output_callback,
            engine_on_new_lifetime_event_callback
        )
        
        self.bridge_queue = bridge_queue
        self.clear_migrated_blocks_callback = clear_migrated_blocks_callback
        
        # All the batchedrequests that are pushed into the pipeline
        # Note: len(batched_in_pipeline) <= pp_size and batches are appended in FIFO
        self.batches_in_pipeline = []
        self.batches_ret_futures = []

        self.context_workers = context_workers
        self.migration_pairs = []
    
    def _free_request_resources(self, request_id: int):
        super()._free_request_resources(request_id)
        self.request_events.pop(request_id)
        self.request_outputs.pop(request_id)
        
    def init_migrate_pairs(self):
        # 检查worker所部署分层是否重叠
        def check_overlap(context: ParallelConfig, decode: ParallelConfig):
            # 检查流水线是否重叠
            context_layers_per_worker = self.model_config.get_num_layers() // context.pipeline_parallel_size
            decode_layers_per_worker = self.model_config.get_num_layers() // decode.pipeline_parallel_size
            context_pp_start = context.pipeline_parallel_rank * context_layers_per_worker
            decode_pp_start = decode.pipeline_parallel_rank * decode_layers_per_worker
            context_pp_range = list(range(context_pp_start, context_pp_start + context_layers_per_worker))
            decode_pp_range = list(range(decode_pp_start, decode_pp_start + decode_layers_per_worker))
            overlap_pp = sorted(set(context_pp_range) & set(decode_pp_range))

            if overlap_pp:     # 流水线重叠
                # 检查张量是否重叠
                context_heads_per_worker = self.model_config.get_num_heads() // context.tensor_parallel_size
                decode_heads_per_worker = self.model_config.get_num_heads() // decode.tensor_parallel_size
                context_tp_start = context.tensor_parallel_rank * context_heads_per_worker
                decode_tp_start = decode.tensor_parallel_rank * decode_heads_per_worker
                context_tp_range = list(range(context_tp_start, context_tp_start + context_heads_per_worker))
                decode_tp_range = list(range(decode_tp_start, decode_tp_start + decode_heads_per_worker))
                overlap_tp = sorted(set(context_tp_range) & set(decode_tp_range))

                if overlap_tp:      # 张量重叠
                    context_layer_idxes = [i - context_pp_range[0] for i in overlap_pp]
                    decode_layer_idxes = [i - decode_pp_range[0] for i in overlap_pp]
                    context_head_idxes = [i - context_tp_range[0] for i in overlap_tp]
                    decode_head_idxes = [i - decode_tp_range[0] for i in overlap_tp]
                    return (context_layer_idxes[0], context_layer_idxes[-1] + 1), (decode_layer_idxes[0], decode_layer_idxes[-1] + 1), \
                            (context_head_idxes[0], context_head_idxes[-1] + 1), (decode_head_idxes[0], decode_head_idxes[-1] + 1)
                else:
                    return None
            else:
                return None

        for context_stage in self.context_workers:
            for context_worker in context_stage:
                for decode_stage in self.workers:
                    for decode_worker in decode_stage:
                        context_pc = ray.get(context_worker.get_parallel_config.remote())
                        decode_pc = ray.get(decode_worker.get_parallel_config.remote())
                        overlap_res = check_overlap(context_pc, decode_pc)
                        if overlap_res:
                            context_layer_bound, decode_layer_bound, context_head_bound, decode_head_bound = overlap_res
                            self.migration_pairs.append((context_worker, decode_worker, context_layer_bound, decode_layer_bound, context_head_bound, decode_head_bound))
        print(f"\033[1;35m migration_pairs: {self.migration_pairs} \033[0m")
        
    @staticmethod
    async def _transfer_chunks(pairs, source, target):
        # Keep only one wave in flight. For eight Llama-2 layers and block size
        # 16, eight blocks contain 16 MiB of K/V, independent of prompt length.
        chunk = 8
        for start in range(0, len(source), chunk):
            handles = []
            for src, dst, src_layers, dst_layers, src_heads, dst_heads in pairs:
                payload = src.send_kvcache.remote(source[start:start + chunk], src_layers, src_heads)
                handles.append(dst.receive_kvcache.remote(
                    target[start:start + chunk], dst_layers, dst_heads, payload))
            await asyncio.gather(*handles)

    async def _migrate_blocks(
        self,
        migrating_req: MigratingRequest
    ) -> None:
        """
        Migrate one request from the context engine to the decoding engine
        
        This function will be called be the decoding stage scheduler
        
        This function performs the following steps:
        - Allocate blocks on the decoding engine's side
        - Transfer the blocks
        - Clear the blocks on the context engine's side
        """
        # Allocate blocks on the decoding engine's side
        
        # Here we temporarily backup the generated tokens and generated token ids
        # since we are going to overwrite them later when allocating blocks
        generated_token_bkup = migrating_req.req.generated_tokens
        generated_token_ids_bkup = migrating_req.req.generated_token_ids
        migrating_req.req.generated_tokens = []
        migrating_req.req.generated_token_ids = []
        self.block_manager.allocate_blocks(migrating_req.req)
        migrating_req.req.generated_tokens = generated_token_bkup
        migrating_req.req.generated_token_ids = generated_token_ids_bkup
        
        target_block_indexes = self.block_manager.get_block_table(migrating_req.req.request_id)
        assert len(target_block_indexes) == len(migrating_req.block_indexes)
        
        # Transfer the blocks
        self.engine_on_new_lifetime_event_callback(
            migrating_req.req.request_id,
            LifetimeEvent(LifetimeEventType.MigrationBegin)
        )


        # 仅支持流水线并行，不支持张良并行
        # 重叠分层间进行KVCache传输
        await self._transfer_chunks(self.migration_pairs, migrating_req.block_indexes, target_block_indexes)

        self.engine_on_new_lifetime_event_callback(
            migrating_req.req.request_id,
            LifetimeEvent(LifetimeEventType.MigrationEnd)
        )
    
        # Clear the blocks on the context engine's side
        self.clear_migrated_blocks_callback(migrating_req)
            
    async def _step(self) -> None:
        """
        Run one step of inference on the batch of requests chosen by the scheduler.
        Note: if pipeline parallelism is used, one step only kicks one stage of execution,
        and each request needs #pp steps in total to generate one token.
        """

        pp_size = self.parallel_config.pipeline_parallel_size
        tp_size = self.parallel_config.tensor_parallel_size

        # pick next batch from scheduler
        # this may trigger migration if some requests are still at context stage
        # this may trigger swap_in if some requests have been swapped out to CPU
        # this may also trigger swap_out if GPU blocks are not enough
        batched_requests = self.scheduler.get_next_batch()

        if len(batched_requests) == 0:
            self.batches_in_pipeline.append(batched_requests)
            self.batches_ret_futures.append(None)
            await asyncio.sleep(SLEEP_WHEN_DECODING_NO_REQUEST)
        else:
            # Log down the lifetime event
            for request in batched_requests.requests:
                self.engine_on_new_lifetime_event_callback(
                    request.request_id,
                    LifetimeEvent(LifetimeEventType.DecodingBegin),
                    True
                )
                
            # Allocate blocks as needed
            self.block_manager.allocate_blocks_batched(batched_requests)

            # Check if all requests are on GPU (i.e. not swapped out)
            assert self.block_manager.is_all_requests_on_gpu(
                batched_requests
            ), "Some requests are currently swapped out to CPU"

            # push the batch into pipeline
            batched_requests.start_one_iteration(time.time())
            self.batches_in_pipeline.append(batched_requests)
            # remote_calls = self._remote_call_all_workers_async(
            #     "step",
            #     batched_requests.get_request_ids(),
            #     batched_requests.get_input_tokens_batched(),
            #     batched_requests.get_first_token_indexes(),
            #     self.block_manager.get_partial_block_table(
            #         batched_requests.get_request_ids()
            #     ),
            # )
            remote_call = self.remote_forward_async(
                batched_requests.get_request_ids(),
                batched_requests.get_input_tokens_batched(),
                batched_requests.get_first_token_indexes(),
                self.block_manager.get_partial_block_table(
                    batched_requests.get_request_ids()
                ),
            )
            # only the leader of the last stage return valid output, i.e., generated tokens ids
            # self.batches_ret_futures.append(remote_calls[(pp_size - 1) * tp_size])
            self.batches_ret_futures.append(remote_call)

        # output buffer
        finished_reqs = []

        if len(self.batches_in_pipeline) == self.parallel_config.pipeline_parallel_size:
            # if the pipeline is full, block until the earliest batch returns
            # if pipeline parallelism is not used, i.e., pp = 1, this should always be true
            if self.batches_ret_futures[0] is None:
                self.batches_in_pipeline.pop(0)
                self.batches_ret_futures.pop(0)
            else:
                # generated_tokens_ids = await self.batches_ret_futures[0]
                generated_tokens_ids, _ = await self.batches_ret_futures[0]
                end_time = time.time()
                # LLaMA: add a space to the front for token begins with SPIECE_UNDERLINE("▁")
                if (self.model_config.hf_config.model_type == "llama"):
                    SPIECE_UNDERLINE = "▁"
                    if generated_tokens_ids != [] and (max(generated_tokens_ids) > self.model_config.hf_config.vocab_size or min(generated_tokens_ids) < 0):
                        # print('Warning: generated token id exceeds vocab size', f'generated_tokens_ids: {generated_tokens_ids}')
                        generated_tokens_ids = [max(0, min(x, self.model_config.hf_config.vocab_size - 1)) for x in generated_tokens_ids]
                    _tokenlist = self.tokenizer.convert_ids_to_tokens(generated_tokens_ids)
                    generated_tokens = []
                    for _token in _tokenlist:
                        newstr = self.tokenizer.convert_tokens_to_string([_token,])
                        if (_token.startswith(SPIECE_UNDERLINE)):
                            newstr = " " + newstr
                        generated_tokens.append(newstr)
                else:
                    generated_tokens = [
                        self.tokenizer.decode(gen_token_id, skip_special_tokens=True)
                        for gen_token_id in generated_tokens_ids
                    ]

                finished_batch = self.batches_in_pipeline[0]
                finished_batch.finish_one_iteration(
                    generated_tokens, generated_tokens_ids, end_time
                )

                for request, new_token, new_token_id in zip(
                    finished_batch.requests, generated_tokens, generated_tokens_ids
                ):
                    self.engine_on_new_step_output_callback(
                        request.request_id,
                        StepOutput(request, new_token, new_token_id)
                    )
                    if request.is_finished:
                        self.engine_on_new_lifetime_event_callback(
                            request.request_id,
                            LifetimeEvent(LifetimeEventType.DecodingEnd)
                        )
                finished_reqs = self.scheduler.pop_finished_requests()

                # free blocks for finished requests
                self.block_manager.free_blocks_batched(finished_reqs)
                self._remote_call_all_workers_async(
                    "clear_request_resource_batched", finished_reqs
                )

                # pop the finished batch
                self.batches_in_pipeline.pop(0)
                self.batches_ret_futures.pop(0)

        # proactive request migraion
        await self.scheduler.post_process()
    
    async def start_event_loop(self):
        async def event_loop1():
            # Event loop 1. Add migrating request to the scheduler
            while True:
                migrating_req = await self.bridge_queue.get()
                await self.scheduler.add_request(migrating_req)
                self.bridge_queue.task_done()
        
        async def event_loop2():
            # Event loop 2. Run step()
            while True:
                await self._step()
                await asyncio.sleep(SLEEP_IN_EACH_EVENT_LOOP)
        
        async def event_loop3():
            # Event loop 3. Print engine status
            while True:
                self.print_engine_status()
                await asyncio.sleep(PRINT_STATUS_INTERVAL)
                
        await asyncio.gather(event_loop1(), event_loop2(), event_loop3())
    
    def print_engine_status(self):
        self.block_manager.print_block_usage()
        self.scheduler.print_status()
        