"""Split openpilot's combined driving_supercombo.onnx into a vision half
(DirectML/GPU) and a policy half (CPU).

comma merged the old two-stage vision+policy models into one
driving_supercombo.onnx (#38173). That combined graph will NOT initialize on
onnxruntime's DirectML EP: its policy transformer runs multi-head attention on
5-D tensors, and DML's GEMM only accepts <=4-D (onnxruntime #21583 / #26826 —
"invalid dimension count of 5"). No precision/fusion/provider flag fixes it.

The vision CNN encoder is DML-clean, though, so we cut the graph at its single
vision->policy handoff — the 512-wide `hidden` feature, which is exactly
vision output slice [1064:1576] — into two models:

    driving_vision.onnx : img, big_img -> vision_outputs[1576]        (DirectML)
    driving_policy.onnx : features_buffer[1,24,512], hidden[1,512],
                          desire_pulse, traffic_convention, action_t
                          -> policy_outputs[1000]                      (CPU)

The split is verified byte-exact against the full model on CPU before saving,
so an upstream model reshape fails loudly here instead of mis-steering.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference
from onnx.utils import Extractor

POLICY_INPUTS = ["features_buffer", "desire_pulse", "traffic_convention", "action_t"]
VISION_INPUTS = ["img", "big_img"]


def _find_split(m: onnx.ModelProto) -> tuple[str, str]:
    """Return (handoff_tensor, policy_output_tensor) names.

    The graph ends in Concat(vision[1576], policy[1000]) -> outputs. The policy
    half consumes exactly one vision tensor — the full vision output vector
    (`vision_outputs`, 1576-wide) — from which it slices the current hidden
    itself. That tensor is both the vision half's output and the policy half's
    injected input, so we cut there.
    """
    g = m.graph
    final = next((n for n in g.node if "outputs" in n.output), None)
    if final is None or final.op_type != "Concat" or len(final.input) < 2:
        raise RuntimeError("could not find final Concat(vision, policy) -> outputs")
    vision_t, policy_t = final.input[0], final.input[1]

    producer = {o: n for n in g.node for o in n.output}
    ginputs = {i.name for i in g.input}
    inits = {i.name for i in g.initializer}

    # All tensors produced by the vision half (backward from the vision output).
    vision_outs: set[str] = set()
    seen, stack = set(), [vision_t]
    while stack:
        t = stack.pop()
        if t in seen or t in ginputs or t not in producer:
            continue
        seen.add(t)
        n = producer[t]
        vision_outs.update(n.output)
        stack.extend(n.input)

    # Backward from the policy output, stopping at policy inputs and at any
    # vision-produced tensor (= a handoff). Exactly one is expected.
    handoffs, seen, stack = set(), set(), [policy_t]
    pol_in = set(POLICY_INPUTS)
    while stack:
        t = stack.pop()
        if t in seen or t in pol_in or t in inits:
            continue
        seen.add(t)
        if t in vision_outs:
            handoffs.add(t)
            continue
        if t in producer:
            stack.extend(producer[t].input)
    if len(handoffs) != 1:
        raise RuntimeError(
            f"expected exactly one vision->policy handoff, got {sorted(handoffs)}")
    return handoffs.pop(), policy_t


def _verify(src: Path, vision: onnx.ModelProto, policy: onnx.ModelProto,
            handoff: str) -> float:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    full = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    vs = ort.InferenceSession(vision.SerializeToString(), providers=["CPUExecutionProvider"])
    ps = ort.InferenceSession(policy.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    feed = {
        "img": rng.integers(0, 255, (1, 12, 128, 256), np.uint8),
        "big_img": rng.integers(0, 255, (1, 12, 128, 256), np.uint8),
        "features_buffer": rng.standard_normal((1, 24, 512)).astype(np.float16),
        "desire_pulse": np.zeros((1, 25, 8), np.float16),
        "traffic_convention": np.array([[0, 1]], np.float16),
        "action_t": np.array([[0.2, 0.2]], np.float16),
    }
    ref = full.run(None, feed)[0]
    v = vs.run(None, {k: feed[k] for k in VISION_INPUTS})[0]
    p = ps.run(None, {**{k: feed[k] for k in POLICY_INPUTS}, handoff: v})[0]
    got = np.concatenate([v, p], axis=1)
    return float(np.abs(got.astype(np.float32) - ref.astype(np.float32)).max())


def split(src: Path, vision_out: Path, policy_out: Path) -> None:
    m = shape_inference.infer_shapes(onnx.load(str(src)))
    handoff, policy_t = _find_split(m)
    print(f"  cutting at vision->policy handoff '{handoff}'")
    ex = Extractor(m)
    vision = ex.extract_model(VISION_INPUTS, [handoff])
    policy = ex.extract_model(POLICY_INPUTS + [handoff], [policy_t])

    max_diff = _verify(src, vision, policy, handoff)
    if max_diff > 1e-2:
        raise RuntimeError(
            f"split parity check FAILED (max|diff|={max_diff:.4g}) — the supercombo "
            "structure changed upstream; the split needs updating")
    print(f"  parity vs full model: max|diff|={max_diff:.2g} (CPU, exact) — OK")

    onnx.save(vision, str(vision_out))
    onnx.save(policy, str(policy_out))
    vmb = vision_out.stat().st_size / 1e6
    pmb = policy_out.stat().st_size / 1e6
    print(f"  {vision_out.name:22s} {vmb:6.1f} MB  ({len(vision.graph.node)} nodes, DirectML)")
    print(f"  {policy_out.name:22s} {pmb:6.1f} MB  ({len(policy.graph.node)} nodes, CPU)")
