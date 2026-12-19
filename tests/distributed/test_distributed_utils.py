# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import itertools
import os
import tempfile
from contextlib import contextmanager
from datetime import timedelta
from unittest import skipUnless
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from parameterized import parameterized

from accelerate.accelerator import Accelerator
from accelerate.test_utils.testing import AccelerateTestCase
from accelerate.utils import is_torch_version


if dist.is_available() and is_torch_version(">=", "2.6"):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor


@contextmanager
def _distributed_context(rank, directory, world_size=4):
    environment = {
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": str(world_size),
        "LOCAL_WORLD_SIZE": str(world_size),
    }
    with patch.dict(os.environ, environment), patch("torch._C._get_accelerator", return_value=torch.device("cpu")):
        dist.init_process_group(
            "gloo",
            init_method=f"file://{directory}/rendezvous",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=60),
        )
        try:
            yield
        finally:
            dist.destroy_process_group()


def _gradient_clipping_worker(rank, directory):
    with _distributed_context(rank, directory):
        mesh = init_device_mesh("cpu", (4,))
        # Same seed on every rank, so all ranks build the same reference gradients.
        torch.manual_seed(0)
        for norm_type, distributed, max_norm, gradient_pattern, foreach in itertools.product(
            (0.0, 2.0, float("inf")),
            ((False, False), (True, True), (False, True)),
            (1.0, 10000.0),
            ("random", "zero", "partial"),
            (None, True),
        ):
            parameters, reference = [], []
            for index, is_distributed in enumerate(distributed):
                gradient = torch.randn(8, 8)
                if gradient_pattern == "zero" or (gradient_pattern == "partial" and index == 0):
                    gradient.zero_()
                elif gradient_pattern == "partial":
                    # Only one shard of the second gradient is nonzero.
                    gradient[2:] = 0
                expected = torch.nn.Parameter(torch.zeros_like(gradient))
                expected.grad = gradient.clone()
                reference.append(expected)
                if is_distributed:
                    gradient = distribute_tensor(gradient, mesh, [Shard(0)])
                parameter = torch.nn.Parameter(torch.zeros_like(gradient))
                parameter.grad = gradient
                parameters.append(parameter)
            expected_norm = torch.nn.utils.clip_grad_norm_(reference, max_norm, foreach=foreach, norm_type=norm_type)
            actual_norm = Accelerator._clip_grad_norm_dtensor_aware(
                None, parameters, max_norm, foreach=foreach, norm_type=norm_type
            )
            torch.testing.assert_close(
                actual_norm.full_tensor() if isinstance(actual_norm, DTensor) else actual_norm, expected_norm
            )
            for parameter, expected in zip(parameters, reference):
                grad = parameter.grad.full_tensor() if isinstance(parameter.grad, DTensor) else parameter.grad
                torch.testing.assert_close(grad, expected.grad)


def _prepare_model_after_evaluation_worker(rank, directory, mixed_precision, dynamo_backend):
    with _distributed_context(rank, directory, world_size=2):
        accelerator = Accelerator(cpu=True, mixed_precision=mixed_precision, dynamo_backend=dynamo_backend)
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(model.weight)
        original_model = model
        model = accelerator.prepare_model(model, evaluation_mode=True)
        original_forward = getattr(original_model, "_original_forward", None)
        with torch.no_grad():
            model.eval()(torch.ones(1, 1))
        assert accelerator.prepare_model(model, evaluation_mode=True) is model

        optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
        model, optimizer = accelerator.prepare(model, optimizer)
        loss = (model.train()(torch.ones(1, 1)) - (1 + 2 * rank)).square().mean() / 2
        accelerator.backward(loss)
        optimizer.step()

        weights = accelerator.gather(next(model.parameters()).detach()).flatten()
        assert weights.tolist() == [0.5, 0.5]
        distributed_model = model if dynamo_backend == "no" else model._orig_mod
        assert isinstance(distributed_model, torch.nn.parallel.DistributedDataParallel)
        assert accelerator.unwrap_model(model, keep_torch_compile=False) is original_model
        assert getattr(original_model, "_original_forward", None) is original_forward
        assert accelerator.prepare_model(model) is model
        assert len(accelerator._models) == 1


class DistributedUtilsTester(AccelerateTestCase):
    @skipUnless(
        dist.is_available() and dist.is_gloo_available() and is_torch_version(">=", "2.6"),
        "Requires distributed Gloo and PyTorch >= 2.6",
    )
    def test_clip_grad_norm_dtensor_aware(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_gradient_clipping_worker, args=(directory,), nprocs=4, join=True)

    @parameterized.expand([("no", "no"), ("bf16", "no"), ("no", "eager")])
    @skipUnless(dist.is_available() and dist.is_gloo_available(), "Requires distributed Gloo")
    def test_prepare_model_after_evaluation(self, mixed_precision, dynamo_backend):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _prepare_model_after_evaluation_worker,
                args=(directory, mixed_precision, dynamo_backend),
                nprocs=2,
                join=True,
            )
