"""Named conditions. A is shared across the two MAS ablations."""

import random
from functools import partial

from architectures.empathy_mas_c import empathy_mas_c
from experiments.controls import generate_control, retrieval_generator
from experiments.retrieval import LengthSampler, filtered, global_top_k

TRANSFER = (
    "empathy_mas_c",
    "empathy_rag",
    "empathy_chain",
    "empathy_trace",
    "empathy_insideout",
    "empathy_zero_shot",
    "empathy_few_shot",
)
SUITES = {
    "abcd": ("A", "B", "C", "D"),
    "main": (*TRANSFER, "empathy_ektc"),
    "transfer": TRANSFER,
    "components": ("A", "D", "no_planner", "no_selector"),
    "retrieval": ("A", "B", "C", "D", "retrieval_generator"),
    "length": ("empathy_mas_c", "empathy_zero_shot_short", "few_short"),
}


class Conditions:
    def __init__(self, names, retriever, k, seed, train=None):
        self.names, self.retriever, self.k, self.seed = names, retriever, k, seed
        self.sampler = LengthSampler(retriever) if "C" in names else None
        self.train = train

    def functions(self, item, registry, anchors):
        context, uid = item["context"], item["conv_id"]
        for name in self.names:
            if name in registry:
                fn = registry[name]
                if name in ("empathy_rag", "empathy_mas_c"):
                    fn = partial(fn, top_k=self.k)
            elif name == "retrieval_generator":
                fn = partial(
                    retrieval_generator, retriever=self.retriever, top_k=self.k
                )
            elif name == "few_short":
                examples = random.Random(f"{self.seed}:{uid}").sample(self.train, 3)
                fn = partial(generate_control, examples=examples)
            else:

                def select(emotion, variant=name):
                    if variant == "D":
                        return []
                    if variant == "B":
                        return global_top_k(self.retriever, context, self.k)
                    if variant == "C":
                        return self.sampler.sample(anchors[uid], self.seed, uid)
                    return filtered(self.retriever, context, emotion, self.k)

                fn = partial(
                    empathy_mas_c,
                    retriever=self.retriever,
                    top_k=self.k,
                    examples=select,
                    planner=name != "no_planner",
                    selector=name != "no_selector",
                )
            yield name, fn
