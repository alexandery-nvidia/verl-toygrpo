# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import contextlib
import hashlib
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TypedDict

import numpy as np
import psutil
import ray
import torch
from cudagym import (
    CompilationRequest,
    CompilationResult,
    CompileServer,
    ExampleClient,
    ExecutionResult,
    GPUServer,
    GpuType,
)
from cudagym.envs import cudacpp
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.named_sharding import NamedSharding
from nemo_rl.distributed.virtual_cluster import PY_EXECUTABLES, RayVirtualCluster
from nemo_rl.distributed.worker_groups import RayWorkerBuilder, RayWorkerGroup
from nemo_rl.environments import cpp_cuda_kernel_eval
from nemo_rl.environments.cpp_cuda_kernel_eval_utils import (
    CppEvalConfig,
    CppKernelExecResult,
    graceful_eval_cleanup,
)
from nemo_rl.environments.interfaces import (
    EnvironmentInterface,
    EnvironmentReturn,
)
from nemo_rl.environments.metrics import (
    calculate_pass_rate_per_prompt,
)
from nemo_rl.environments.utils import chunk_list_to_workers


class CppCudaEnvConfig(TypedDict):
    num_workers: int
    stop_strings: Optional[List[str]] = None  # Default stop strings for this env

    num_trials: int = 1
    measure_performance: bool = True
    timeout: int = 300
    verbose: bool = True
    weights: dict[str, float] = {
        "format": 1,
        "compiled": 2,
        "executed": 2,
        "correctness": 4,
        "performance": 8,
    }


@ray.remote
class HFVerifyWorker:
    def __init__(self, eval_config: CppEvalConfig):
        self.eval_config = eval_config

        def _find_free_port() -> int:
            s = socket.socket()
            s.bind(("", 0))
            port = s.getsockname()[1]
            s.close()
            return port

        compile_port = _find_free_port()
        gpu_port = _find_free_port()

        # Allow GPU server to start even if Ray already has GPU processes on the node
        os.environ["CUDAGYM_ALLOW_PREEXISTING_GPU_PROCESSES"] = "1"

        self.compile_server = CompileServer(
            artifacts_dir=Path(__file__).parent / self.eval_config.artifacts_dir,
            url=f"http://localhost:{compile_port}",
            start_new_session=True,
            log_file_name="compile_server.log",
        )
        self.gpu_server = GPUServer(
            artifacts_dir=Path(__file__).parent / self.eval_config.artifacts_dir,
            url=f"http://localhost:{gpu_port}",
            start_new_session=True,
            log_file_name="gpu_server.log",
        )

        # Wait for both servers to be ready
        self.compile_server.wait_for_connection(timeout=30)
        self.gpu_server.wait_for_connection(timeout=30)

        # Single shared async client
        self._client = ExampleClient()

        # Asyncio loop for this actor
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

    def verify(self, data: BatchedDataDict) -> List[Tuple[float, CppKernelExecResult]]:
        """Compile and execute driver-kernel minibatch using CudaGym and compute rewards."""
        prompts: list[str] = data["prompts"]
        completions: list[str] = data["completions"]
        kernel_eval_results = self.evaluate_batch(prompts, completions)
        rewards = [(self.get_reward(result, self.eval_config.weights), result) for result in kernel_eval_results]
        return rewards

    def evaluate_batch(self, prompts: list[str], completions: list[str]):
        kernel_eval_results: list[CppKernelExecResult] = []

        # Build compilation requests
        compilation_requests: list[tuple[int, CompilationRequest]] = []  # (index, request)
        for idx, (prompt, completion) in enumerate(zip(prompts, completions)):
            kernel_eval_result = CppKernelExecResult(original_prompt=prompt, original_completion=completion)

            # Check formatting
            if not cpp_cuda_kernel_eval.check_inline_format(completion, "cpp"):
                # Invalid format
                kernel_eval_result.metadata["format_error"] = "Invalid completion format"
                kernel_eval_results.append(kernel_eval_result)
                continue

            # If format is valid, extract code
            try:
                driver_code = cpp_cuda_kernel_eval.get_code(prompt, "cpp")
                kernel_code = cpp_cuda_kernel_eval.get_code(completion, "cpp")

                # Add timing harness to driver code
                driver_code = cudacpp.add_timing_harness(driver_code)
            except Exception as e:
                # Code extraction failed
                kernel_eval_result.metadata["format_error"] = f"Code extraction failed: {e}"
                kernel_eval_results.append(kernel_eval_result)
                continue

            # Code extraction succeeded
            kernel_eval_result.formatted = True
            kernel_eval_results.append(kernel_eval_result)

            # Hash kernel to create unique name
            m = hashlib.sha256()
            m.update(kernel_code.encode("utf-8"))
            kernel_name = m.hexdigest()
            job_name = f"job_{idx}_{kernel_name}"

            # Create compilation request
            try:
                compilation_request = cudacpp.create_compilation_request(
                    job_name=job_name,
                    driver_code=driver_code,
                    kernel_code=kernel_code,
                    sm_version=GpuType.current().sm,
                )
                compilation_requests.append((idx, compilation_request))
            except Exception as e:
                kernel_eval_result.metadata["format_error"] = str(e)
                kernel_eval_results.append(kernel_eval_result)
                continue

        # Send all compilation requests
        async def _compile_all(
            compilation_requests: list[tuple[int, CompilationRequest]],
        ):
            tasks = [
                (
                    idx,
                    self._client.submit(
                        self.compile_server.url + "/compile",
                        request,
                        CompilationResult,
                    ),
                )
                for idx, request in compilation_requests
            ]
            gathered = await asyncio.gather(*[t[1] for t in tasks], return_exceptions=True)
            return {tasks[i][0]: gathered[i] for i in range(len(gathered))}

        compilation_results: dict[int, CompilationResult | Exception] = self._loop.run_until_complete(
            _compile_all(compilation_requests)
        )  # map index -> compilation result

        # Build execution requests
        execution_requests: list[tuple[int, cudacpp.ExecutionRequest]] = []  # (index, request)
        for idx, compilation_result in compilation_results.items():
            kernel_eval_result = kernel_eval_results[idx]
            if isinstance(compilation_result, Exception):
                # Exception thrown
                kernel_eval_result.metadata["compilation_error"] = str(compilation_result)
            elif not compilation_result.success:
                # Compilation failed
                kernel_eval_result.metadata["compilation_stdout"] = compilation_result.stdout
                kernel_eval_result.metadata["compilation_stderr"] = compilation_result.stderr
                kernel_eval_result.metadata["compilation_exception"] = compilation_result.exception
            else:
                # Compilation succeeded
                kernel_eval_result.compiled = True

                # Create execution request
                execution_request = cudacpp.create_execution_request(
                    job_name=compilation_result.job_name,
                    binary_path=compilation_result.output_path,
                    n_runs=self.eval_config.num_trials,
                )
                execution_requests.append((idx, execution_request))

        # Send all execution requests
        async def _exec_all(
            execution_requests: list[tuple[int, cudacpp.ExecutionRequest]],
        ):
            tasks = [
                (
                    idx,
                    self._client.submit(self.gpu_server.url + "/gpu", execution_request, ExecutionResult),
                )
                for idx, execution_request in execution_requests
            ]
            gathered = await asyncio.gather(*[t[1] for t in tasks], return_exceptions=True)
            return {tasks[i][0]: gathered[i] for i in range(len(gathered))}  # map index -> result

        execution_results: dict[int, ExecutionResult | Exception | None] = self._loop.run_until_complete(
            _exec_all(execution_requests)
        )  # map index -> execution result

        # Process execution results
        for idx, kernel_eval_result in enumerate(kernel_eval_results):
            if idx not in execution_results:
                # We only care about idx where the compilation succeeded and we sent an execution request
                continue

            execution_result = execution_results[idx]
            if isinstance(execution_result, Exception):
                # Exception thrown
                kernel_eval_result.metadata["execution_error"] = str(execution_result)
            elif not all(execution_result.successes):
                # Exception thrown within execution
                # NB: successes being True means that proc.returncode == 0, or the driver ran without issues
                # To check if the test case passed, we need to check the stdout
                failure_runs = [i for i, ok in enumerate(execution_result.successes) if not ok]
                error_messages = [execution_result.stderrs[i] for i in failure_runs]
                kernel_eval_result.metadata["execution_stderr"] = "\n".join(error_messages)
            elif not all("passed" in stdout for stdout in execution_result.stdouts):
                # Executed but was incorrect
                kernel_eval_result.executed = True
                kernel_eval_result.metadata["execution_stdout"] = "\n".join(execution_result.stdouts)
            else:
                # Success
                kernel_eval_result.executed = True
                kernel_eval_result.correctness = True

                # Extract performance metrics
                try:
                    times_per_run = [
                        cudacpp.extract_runtime(s) for s in execution_result.stdouts
                    ]  # TODO: look at extract_runtime
                    # Assume a single test case per run
                    if (
                        times_per_run
                        and times_per_run[0]
                        and "CudaC" in times_per_run[0][0]
                        and "PyTorch" in times_per_run[0][0]
                    ):
                        c_avg = sum(tr[0]["CudaC"] for tr in times_per_run) / len(times_per_run)
                        r_avg = sum(tr[0]["PyTorch"] for tr in times_per_run) / len(times_per_run)
                        if c_avg > 0 and r_avg > 0:
                            speedup = r_avg / c_avg
                            kernel_eval_result.runtime = c_avg
                            kernel_eval_result.ref_exec_eager_time = r_avg
                            kernel_eval_result.speedup = speedup
                except Exception:
                    pass

                kernel_eval_result.metadata["execution_stdout"] = "\n".join(execution_result.stdouts)

        return kernel_eval_results

    def get_reward(self, result: CppKernelExecResult, weights: dict[str, float]) -> float:
        """Compute reward from a single CppKernelExecResult using the provided weights."""
        reward = 0.0
        # Format reward
        if result.formatted:
            reward += weights.get("format", 0.0)
        else:
            return reward

        # Compilation reward
        if result.compiled:
            reward += weights.get("compiled", 0.0)
        else:
            return reward

        # Execution reward
        if result.executed:
            reward += weights.get("executed", 0.0)
        else:
            return reward

        # Correctness reward
        if result.correctness:
            reward += weights.get("correctness", 0.0)
        else:
            return reward

        # Performance reward
        try:
            if result.speedup != -1.0:
                reward += self.normalize_perfomance_reward(result.speedup, scale=weights["performance"])
        except Exception:
            pass

        return reward

    def normalize_perfomance_reward(
        self,
        speedup,
        clip_max=10.0,
        scale=4.0,
    ):
        """Clip speedup, log-scale it, and normalize it to [0, scale].

        Args:
            speedup (float): The speedup of the model compared to the baseline.
            clip_max (float): The maximum speedup to consider.
            scale (float): The scale of the reward.

            Returns:   reward in [0 , scale]
        """
        # Floor at 1.0 so slower-than-baseline never gets a penalty
        s = max(1.0, min(speedup, clip_max))
        # Log-scale
        val = math.log2(s)
        # Normalise so "clip_max" gets scale rewards
        reward = scale * val / math.log2(clip_max)
        return reward


class CppCudaEnvironmentMetadata(TypedDict):
    ground_truth: str


# @ray.remote
class CppCudaEnvironment(EnvironmentInterface):
    def __init__(
        self,
        cluster: RayVirtualCluster,
        config: CppCudaEnvConfig,
    ):
        self.config = config
        # self.num_workers = config["num_workers"]
        self.eval_config = CppEvalConfig(
            num_trials=config["num_trials"],
            measure_performance=config["measure_performance"],
            timeout=config["timeout"],
            verbose=config["verbose"],
            weights=config["weights"],
        )

        # self.workers = [
        #     HFVerifyWorker.options(
        #         runtime_env={"py_executable": HFVerifyWorker.DEFAULT_PY_EXECUTABLE}
        #     ).remote(self.eval_config)
        #     for _ in range(self.num_workers)
        # ]

        # node_bundle_indices = None
        # self.tensor_parallel_size = 1
        worker_builder_cls = "nemo_rl.environments.cpp_cuda_environment.HFVerifyWorker"

        # Unset CUDA_VISIBLE_DEVICES. This ensures that if CUDA_VISIBLE_DEVICES
        # was set in the environment that launched the CudaEnvironment actor (e.g., by Slurm or user),
        # it is cleared. When HFVerifyWorker actors are subsequently created (which request num_gpus=1),
        # Ray's own mechanism for setting CUDA_VISIBLE_DEVICES for those workers will take effect
        # without interference from a potentially pre-existing, broader, or conflicting setting.
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            del os.environ["CUDA_VISIBLE_DEVICES"]

        worker_builder = RayWorkerBuilder(
            worker_builder_cls,
            self.eval_config,
        )

        # One HFVerifyWorker per physical node
        world_size = cluster.node_count()
        sharding_annotations = NamedSharding(layout=np.arange(world_size), names=["data_parallel"])

        self.worker_group = RayWorkerGroup(
            cluster,
            worker_builder,
            workers_per_node=1,
            name_prefix="cpp_cuda_env",
            bundle_indices_list=None,
            sharding_annotations=sharding_annotations,
        )
        self.dp_size = self.worker_group.world_size  # // self.tensor_parallel_size
        print(f"CppCudaEnvironment total workers: {self.dp_size}")

    def shutdown(self):
        # shutdown all workers
        for worker in self.workers:
            ray.kill(worker)

    def step(
        self,
        message_log_batch: List[List[Dict[str, str]]],
        metadata: List[CppCudaEnvironmentMetadata],
    ) -> EnvironmentReturn:
        """Runs a step in the c++ cuda environment.

        Args:
            message_log: List[List[Dict[str, str]]]. A batch of OpenAI-API-like message logs that represent interactions with the LLM.
            metadata: List[CppCudaEnvironmentMetadata]. Empty for CUDA environment, because no ground truth.

        Returns:
            EnvironmentReturn: A tuple containing:
                - List[Dict[str, str]]: Observations/completions batch
                - List[Dict]: Updated metadata
                - List[str]: Next stop strings for the next turn
                - Tensor: Rewards tensor
                - Tensor: Done flags tensor
        """
        # Extract the user prompts and assistant's completions from the message history
        user_prompt_batch = []
        assistant_completion_batch = []
        for conversation in message_log_batch:
            # Extract user prompt (assuming the first user message is the main prompt)
            # Each message list should have at least one user prompt
            user_prompts = [interaction["content"] for interaction in conversation if interaction["role"] == "user"]
            user_prompt_batch.append(
                user_prompts[0] if user_prompts else ""
            )  # TODO: Handle multiple user turns if necessary

            # Extract assistant completion (assuming the last assistant message is the main completion)
            # Each message list should have at least one assistant completion
            assistant_completions = [
                interaction["content"] for interaction in conversation if interaction["role"] == "assistant"
            ]
            assistant_completion_batch.append(assistant_completions[0] if assistant_completions else "")

        # Chunk data for workers
        # chunked_user_prompt_batch = chunk_list_to_workers(
        #     user_prompt_batch, self.num_workers
        # )
        # chunked_assistant_completion_batch = chunk_list_to_workers(
        #     assistant_completion_batch, self.num_workers
        # )

        # # Process each chunk in parallel
        # futures = [
        #     self.workers[i].verify.remote(prompt_chunk, completion_chunk)
        #     for i, (prompt_chunk, completion_chunk) in enumerate(
        #         zip(chunked_user_prompt_batch, chunked_assistant_completion_batch)
        #     )
        # ]

        shards = self.dp_size
        data = BatchedDataDict(
            {"prompts": user_prompt_batch, "completions": assistant_completion_batch}
        )  # make data into BatchedDataDict
        sharded_data = data.shard_by_batch_size(shards, batch_size=None)
        futures = self.worker_group.run_all_workers_multiple_data(  # use this to pass to workers
            "verify",
            data=sharded_data,
        )
        # results = self.worker_group.get_all_worker_results(
        #     futures
        # )  # list of list of tuples (float, CppKernelExecResult)

        results = ray.get(futures)  # list of list of tuples (float, CppKernelExecResult)

        # flatten the results
        results = [item for sublist in results for item in sublist]  # list of tuples
        observations = [
            {
                "role": "environment",
                "content": f"Reward: {reward}\n"
                f"Compiled: {eval_metadata.compiled}\n"
                f"Executed: {eval_metadata.executed}\n"
                f"Correctness: {eval_metadata.correctness}\n"
                f"Metadata: {eval_metadata.metadata}\n",
            }  # This gets added to the conversation table during logging
            for reward, eval_metadata in results
        ]

        # create a tensor of rewards and done flags
        rewards = torch.tensor([reward for reward, _ in results]).cpu()
        done = torch.ones_like(rewards).cpu()

        next_stop_strings = [None] * len(message_log_batch)

        return EnvironmentReturn(
            observations=observations,
            metadata=metadata,
            next_stop_strings=next_stop_strings,
            rewards=rewards,
            terminateds=done,
        )

    def global_post_process_and_metrics(self, batch: BatchedDataDict) -> Tuple[BatchedDataDict, dict]:
        """Computes metrics for this environment given a global rollout batch.

        Every rank will run this function, so you're free to use distributed
        calculations if you'd prefer for heavy metrics.
        """
        batch["rewards"] = batch["rewards"] * batch["is_end"]  # set a reward of 0 for any incorrectly ended sequences
        if (batch["rewards"] == 1).float().sum() > 0:
            correct_solution_generation_lengths = (
                (batch["generation_lengths"] - batch["prompt_lengths"])[batch["rewards"] == 1].float().mean().item()
            )
        else:
            correct_solution_generation_lengths = 0

        metrics = {
            # "table": table, TODO @sahilj WIP
            "accuracy": batch["rewards"].mean().item(),
            "pass@samples_per_prompt": calculate_pass_rate_per_prompt(batch["text"], batch["rewards"]),
            "fraction_of_samples_properly_ended": batch["is_end"].float().mean().item(),
            "num_problems_in_batch": batch["is_end"].shape[0],
            "generation_lengths": batch["generation_lengths"].float().mean().item(),
            "prompt_lengths": batch["prompt_lengths"].float().mean().item(),
            "correct_solution_generation_lengths": correct_solution_generation_lengths,
        }

        return batch, metrics
