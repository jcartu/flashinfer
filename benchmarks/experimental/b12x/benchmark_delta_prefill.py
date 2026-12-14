"""Compare sequential SM120 GDN and KDA prefill defaults with the original layout."""

from statistics import median

import torch

from b12x.preparation import PreparedCall
from b12x.sequence._shared.delta_prefill.config import PrefillConfig
from b12x.sequence._shared.delta_prefill.workspace import default_window_tiles
from b12x.testing.benchmark import measure_calls
from b12x.testing.delta_prefill_cases import (
    PrefillCase,
    make_inputs,
    prepared_binding,
    run_binding,
)
from benchmarks.experimental.b12x.common import capture_cuda_graph


def benchmark(case: PrefillCase, *, override_v: int | None = None) -> None:
    tensors = make_inputs(case, device="cuda")
    initial = tensors["recurrent_state"].clone()
    baseline = PrefillConfig(
        v_split=64,
        k_split=1,
        stages=3,
        window_tiles=default_window_tiles(
            case.value_heads, case.tokens, len(case.lengths)
        ),
    ).to_dict()
    override = None if override_v is None else {**baseline, "v_split": override_v}

    def restore():
        tensors["recurrent_state"].copy_(initial)

    def capture(binding):
        graph = capture_cuda_graph(
            lambda: run_binding(case.recipe, binding), warmup=5, prepare=restore
        )
        return PreparedCall(run=graph.replay, produce=restore)

    with (
        prepared_binding(case, tensors, config=baseline) as ref,
        prepared_binding(case, tensors, config=override) as candidate,
    ):
        before = capture(ref)
        output = ref.output.clone()
        state = ref.recurrent_state.clone()
        candidate.output.fill_(float("nan"))
        after = capture(candidate)
        torch.testing.assert_close(candidate.output, output, rtol=0, atol=0)
        torch.testing.assert_close(candidate.recurrent_state, state, rtol=0, atol=0)

        # Two rounds visit the plans in AB then BA order. Eviction and state
        # restoration precede the CUDA events around each graph replay.
        label = "override" if override is not None else "default"
        result = measure_calls({"baseline": before, label: after}, samples=20, rounds=2)
        old = median(result.raw_samples("baseline"))
        new = median(result.raw_samples(label))
        cfg = candidate.plan.selection.config
        print(
            f"{case.name} {label} v{cfg.v_split}_s{cfg.stages}_w{cfg.window_tiles} "
            f"{old:.1f} -> {new:.1f} us ({old / new:.2f}x)",
            flush=True,
        )


def main() -> None:
    if torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("SM120 required")
    props = torch.cuda.get_device_properties(0)
    print(
        props.name, props.multi_processor_count, torch.__version__, torch.version.cuda
    )
    for recipe in ("gdn", "kda"):
        for heads in (16, 32):
            keys = heads if recipe == "kda" else heads // 2
            # On the RTX 5090 the second GDN wave is a control, not a default.
            control = (recipe, heads, props.multi_processor_count) == ("gdn", 32, 170)
            for tokens in (4096, 8192):
                case = PrefillCase(recipe, keys, heads, (tokens,))
                benchmark(case, override_v=16 if control else None)
        # Negative controls: these layouts remain opt-in, not defaults.
        for heads, keys, split in ((40, 20, 16), (48, 16, 32)):
            case = PrefillCase(
                recipe, heads if recipe == "kda" else keys, heads, (4096,)
            )
            benchmark(case, override_v=split)


if __name__ == "__main__":
    main()
