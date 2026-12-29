"""ED-only controls. No test references are passed to either sampler."""

import random
from collections import defaultdict


def global_top_k(retriever, context, k):
    # The global top k is contained in the union of shard-local top k lists.
    query = retriever.encode_query(context)
    candidates = [
        item
        for emotion in sorted(retriever.emotion_indices)
        for item in retriever.search_shard(query, emotion, k)
    ]
    return sorted(candidates, key=lambda x: -x["similarity"])[:k]


class LengthSampler:
    def __init__(self, retriever):
        self.buckets = defaultdict(list)
        for _, examples in retriever.emotion_indices.values():
            for item in examples:
                self.buckets[len(item["gold_response"].split())].append(item)

    def sample(self, lengths, seed, item_id):
        rng = random.Random(f"{seed}:{item_id}")
        draws = {
            n: rng.sample(self.buckets[n], lengths.count(n))
            for n in sorted(set(lengths))
        }
        return [dict(draws[n].pop(), similarity=None) for n in lengths]


def filtered(retriever, context, emotion, k):
    if emotion.lower().strip() not in retriever.emotion_indices:
        raise ValueError(f"No ED shard for predicted emotion {emotion!r}")
    return retriever.retrieve(context, emotion, k)
