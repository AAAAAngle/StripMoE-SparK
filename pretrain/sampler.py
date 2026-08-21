# Copyright (c) ByteDance, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import random
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data.sampler import Sampler


def worker_init_fn(worker_id):
    # https://pytorch.org/docs/stable/notes/randomness.html#dataloader
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class DistInfiniteBatchSampler(Sampler):
    def __init__(self, world_size, rank, dataset_len, glb_batch_size, seed=1, filling=False, shuffle=True):
        assert glb_batch_size % world_size == 0
        self.world_size, self.rank = world_size, rank
        self.dataset_len = dataset_len
        self.glb_batch_size = glb_batch_size
        self.batch_size = glb_batch_size // world_size
        
        self.iters_per_ep = (dataset_len + glb_batch_size - 1) // glb_batch_size
        self.filling = filling
        self.shuffle = shuffle
        self.epoch = 0
        self.seed = seed
        self.indices = self.gener_indices()
    
    def gener_indices(self):
        global_max_p = self.iters_per_ep * self.glb_batch_size  # global_max_p % world_size must be 0 cuz glb_batch_size % world_size == 0
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch + self.seed)
            global_indices = torch.randperm(self.dataset_len, generator=g)
        else:
            global_indices = torch.arange(self.dataset_len)
        filling = global_max_p - global_indices.shape[0]
        if filling > 0 and self.filling:
            global_indices = torch.cat((global_indices, global_indices[:filling]))
        global_indices = tuple(global_indices.numpy().tolist())
        
        seps = torch.linspace(0, len(global_indices), self.world_size + 1, dtype=torch.int)
        local_indices = global_indices[seps[self.rank]:seps[self.rank + 1]]
        self.max_p = len(local_indices)
        return local_indices
    
    def __iter__(self):
        self.epoch = 0
        while True:
            self.epoch += 1
            p, q = 0, 0
            while p < self.max_p:
                q = p + self.batch_size
                yield self.indices[p:q]
                p = q
            if self.shuffle:
                self.indices = self.gener_indices()
    
    def __len__(self):
        return self.iters_per_ep


class DomainBalancedInfiniteBatchSampler(Sampler):
    """Replacement sampler with exact domain and sqrt(dataset-size) weighting."""

    def __init__(self, dataset, world_size, rank, glb_batch_size,
                 samples_per_epoch, domain_weights, seed=3407):
        assert glb_batch_size % world_size == 0
        self.dataset = dataset
        self.world_size = world_size
        self.rank = rank
        self.glb_batch_size = glb_batch_size
        self.batch_size = glb_batch_size // world_size
        self.samples_per_epoch = max(glb_batch_size, int(samples_per_epoch))
        self.iters_per_ep = (self.samples_per_epoch + glb_batch_size - 1) // glb_batch_size
        self.global_samples = self.iters_per_ep * glb_batch_size
        self.seed = seed
        self.epoch = 0

        requested = {}
        for item in domain_weights.split(","):
            name, value = item.split("=", 1)
            requested[name.strip()] = float(value)
        present = Counter(dataset.domains)
        active = {name: weight for name, weight in requested.items() if present[name] and weight > 0}
        missing = sorted(set(present) - set(active))
        if missing:
            raise ValueError(f"domains in manifest have no positive sampling weight: {missing}")
        total_domain_weight = sum(active.values())
        active = {name: value / total_domain_weight for name, value in active.items()}

        dataset_sizes = Counter(zip(dataset.domains, dataset.datasets))
        dataset_normalizers = defaultdict(float)
        for (domain, _), size in dataset_sizes.items():
            dataset_normalizers[domain] += size ** 0.5

        weights = torch.empty(len(dataset), dtype=torch.double)
        for index, (domain, dataset_name) in enumerate(zip(dataset.domains, dataset.datasets)):
            size = dataset_sizes[(domain, dataset_name)]
            dataset_probability = size ** 0.5 / dataset_normalizers[domain]
            weights[index] = active[domain] * dataset_probability / size
        self.weights = weights
        self.present = dict(present)
        self.active = active
        print(f"[balanced sampler] domains={self.present}")
        print(f"[balanced sampler] weights={self.active}")
        print(f"[balanced sampler] samples_per_epoch={self.global_samples:,}")

    def _generate_epoch(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        global_indices = torch.multinomial(
            self.weights,
            num_samples=self.global_samples,
            replacement=True,
            generator=generator,
        ).reshape(self.iters_per_ep, self.glb_batch_size)
        start = self.rank * self.batch_size
        stop = start + self.batch_size
        return global_indices[:, start:stop]

    def __iter__(self):
        while True:
            local_batches = self._generate_epoch()
            self.epoch += 1
            for batch in local_batches:
                yield batch.tolist()

    def __len__(self):
        return self.iters_per_ep


class ModalityDomainBalancedInfiniteBatchSampler(Sampler):
    """Two-level modality/domain sampler with sqrt dataset temperature.

    The first level fixes the RGB/SAR/IR probability.  Inside each modality,
    configured domain weights are normalized over domains that are actually
    present.  Inside a domain, datasets receive probability proportional to
    sqrt(dataset size), preventing both giant-dataset domination and extreme
    oversampling of tiny datasets.
    """

    def __init__(self, dataset, world_size, rank, glb_batch_size,
                 samples_per_epoch, modality_weights, domain_weights,
                 seed=3407):
        assert glb_batch_size % world_size == 0
        if not hasattr(dataset, "modalities"):
            raise TypeError("multimodal sampler requires dataset.modalities")
        self.world_size = world_size
        self.rank = rank
        self.glb_batch_size = glb_batch_size
        self.batch_size = glb_batch_size // world_size
        self.samples_per_epoch = max(glb_batch_size, int(samples_per_epoch))
        self.iters_per_ep = (self.samples_per_epoch + glb_batch_size - 1) // glb_batch_size
        self.global_samples = self.iters_per_ep * glb_batch_size
        self.seed = seed
        self.epoch = 0

        def parse(spec):
            result = {}
            for item in spec.split(","):
                item = item.strip()
                if not item:
                    continue
                name, value = item.split("=", 1)
                result[name.strip()] = float(value)
            return result

        requested_modalities = parse(modality_weights)
        requested_domains = parse(domain_weights)
        modality_sizes = Counter(dataset.modalities)
        active_modalities = {
            name: requested_modalities.get(name, 0.0)
            for name in modality_sizes
            if requested_modalities.get(name, 0.0) > 0
        }
        missing = sorted(set(modality_sizes) - set(active_modalities))
        if missing:
            raise ValueError(
                f"modalities in manifest have no positive sampling weight: {missing}"
            )
        modality_total = sum(active_modalities.values())
        active_modalities = {
            name: value / modality_total for name, value in active_modalities.items()
        }

        domain_sizes = Counter(zip(dataset.modalities, dataset.domains))
        active_domains = {}
        for modality in active_modalities:
            present_domains = [
                domain for (owner, domain), size in domain_sizes.items()
                if owner == modality and size > 0
            ]
            values = {
                domain: requested_domains.get(domain, 1.0)
                for domain in present_domains
            }
            total = sum(max(0.0, value) for value in values.values())
            if total <= 0:
                raise ValueError(f"no positive domain weight for modality {modality}")
            for domain, value in values.items():
                if value > 0:
                    active_domains[(modality, domain)] = value / total

        dataset_sizes = Counter(
            zip(dataset.modalities, dataset.domains, dataset.datasets)
        )
        dataset_normalizers = defaultdict(float)
        for (modality, domain, _), size in dataset_sizes.items():
            dataset_normalizers[(modality, domain)] += size ** 0.5

        weights = torch.empty(len(dataset), dtype=torch.double)
        for index, (modality, domain, dataset_name) in enumerate(zip(
                dataset.modalities, dataset.domains, dataset.datasets)):
            size = dataset_sizes[(modality, domain, dataset_name)]
            dataset_probability = (
                size ** 0.5 / dataset_normalizers[(modality, domain)]
            )
            weights[index] = (
                active_modalities[modality]
                * active_domains[(modality, domain)]
                * dataset_probability
                / size
            )
        self.weights = weights
        self.modality_sizes = dict(modality_sizes)
        self.active_modalities = active_modalities
        self.active_domains = {
            f"{modality}/{domain}": value
            for (modality, domain), value in active_domains.items()
        }
        print(f"[multimodal sampler] modality_sizes={self.modality_sizes}")
        print(f"[multimodal sampler] modality_weights={self.active_modalities}")
        print(f"[multimodal sampler] within_modality_domains={self.active_domains}")
        print(f"[multimodal sampler] samples_per_epoch={self.global_samples:,}")

    def _generate_epoch(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        global_indices = torch.multinomial(
            self.weights,
            num_samples=self.global_samples,
            replacement=True,
            generator=generator,
        ).reshape(self.iters_per_ep, self.glb_batch_size)
        # Shuffle every global batch after weighted sampling so each rank sees
        # a mixture instead of modality-contiguous slices.
        orders = torch.stack([
            torch.randperm(self.glb_batch_size, generator=generator)
            for _ in range(self.iters_per_ep)
        ])
        global_indices = global_indices.gather(1, orders)
        start = self.rank * self.batch_size
        stop = start + self.batch_size
        return global_indices[:, start:stop]

    def __iter__(self):
        while True:
            local_batches = self._generate_epoch()
            self.epoch += 1
            for batch in local_batches:
                yield batch.tolist()

    def __len__(self):
        return self.iters_per_ep


if __name__ == '__main__':
    W = 16
    for rk in range(W):
        ind = DistInfiniteBatchSampler(W, rk, 5024, 5024).gener_indices()
        print(rk, len(ind))
