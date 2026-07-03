"""Split-supercombo driving inference: vision (DirectML) -> policy (CPU).

comma merged the two-stage model into one driving_supercombo.onnx (#38173).
That combined graph will not initialize on DirectML — its policy transformer
runs 5-D multi-head attention and DML's GEMM caps at 4-D. tools/fetch_model.py
splits it back into a DML-clean vision half and a CPU policy half at the single
512-wide `hidden` handoff (== vision output [1064:1576]).

Each step:
  1. vision(img, big_img) -> vision_flat[1576]   (hidden lives at [1064:1576]).
  2. features_buffer = the 24 PAST hidden states sampled at MODEL_CONTEXT_FREQ;
     the policy concatenates the current hidden onto them internally (25 frames).
  3. policy(features_buffer[24], hidden, desire_pulse, traffic_convention,
     action_t) -> policy_flat[1000].
  4. push the current hidden onto the ringbuffer for the next frame.
Returns (vision_flat, policy_flat) exactly as before, so postprocess.decode and
the controller are unchanged.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

from simsteer.core.constants import (
    ACTION_WIDTH,
    DEFAULT_ACTION_T,
    DESIRE_BUFFER_LEN,
    DESIRE_LEN,
    FEATURE_LEN,
    FEATURES_FED,
    FRAME_SKIP,
    VISION_SLICES,
)
from simsteer.paths import model_path

VISION_PATH = model_path("driving_vision.onnx")
POLICY_PATH = model_path("driving_policy.onnx")

_KNOWN_POLICY_INPUTS = {"features_buffer", "desire_pulse",
                        "traffic_convention", "action_t"}


def _make_session(path: Path, providers: list[str]) -> ort.InferenceSession:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing — run `python tools/fetch_model.py`")
    return ort.InferenceSession(str(path), providers=providers)


class DrivingModel:
    """Stateful: holds the feature/desire ringbuffers between steps."""

    FEAT_BUF_LEN = FRAME_SKIP * (FEATURES_FED - 1) + 1   # 93 -> sampled to 24
    DESIRE_BUF_LEN = FRAME_SKIP * DESIRE_BUFFER_LEN       # 100

    def __init__(self, providers: list[str] | None = None,
                 policy_providers: list[str] | None = None) -> None:
        # DirectML accelerates the vision CNN encoder (the expensive half). The
        # policy transformer can't run on DML (5-D attention vs DML's 4-D GEMM)
        # and is tiny (~85 nodes, sub-ms on CPU), so it stays on CPU.
        if providers is None:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        if policy_providers is None:
            policy_providers = ["CPUExecutionProvider"]
        self.vision = _make_session(VISION_PATH, providers)
        self.policy = _make_session(POLICY_PATH, policy_providers)
        self.active_provider = self.vision.get_providers()[0]
        self.policy_provider = self.policy.get_providers()[0]

        # The policy takes the whole vision output (it slices the current hidden
        # itself); that injected input keeps whatever name the split gave it
        # (currently "vision_outputs"). Resolve it rather than hardcode.
        extra = [i.name for i in self.policy.get_inputs()
                 if i.name not in _KNOWN_POLICY_INPUTS]
        if len(extra) != 1:
            raise RuntimeError(
                f"policy model has unexpected inputs: "
                f"{[i.name for i in self.policy.get_inputs()]}")
        self._vision_input = extra[0]

        self._feat_q: deque[np.ndarray] = deque(
            [np.zeros(FEATURE_LEN, np.float32) for _ in range(self.FEAT_BUF_LEN)],
            maxlen=self.FEAT_BUF_LEN)
        self._desire_q: deque[np.ndarray] = deque(
            [np.zeros(DESIRE_LEN, np.float32) for _ in range(self.DESIRE_BUF_LEN)],
            maxlen=self.DESIRE_BUF_LEN)

    def step(self, img: np.ndarray, big_img: np.ndarray | None = None,
             desire: np.ndarray | None = None,
             traffic_convention: tuple[float, float] = (0.0, 1.0),
             action_t: tuple[float, float] | None = None,
             ) -> tuple[np.ndarray, np.ndarray]:
        """Run one inference step. Returns (vision_flat, policy_flat) as
        float32 arrays of shapes (1576,) and (1000,).

        traffic_convention: openpilot sets index int(is_rhd) to 1.0 —
        (0, 1) = drive on the RIGHT (US/EU/AC), (1, 0) = LEFT (UK/JP/AU).
        """
        if big_img is None:
            big_img = img

        # --- Vision (DirectML) ---
        vout = self.vision.run(
            None, {"img": img.astype(np.uint8, copy=False),
                   "big_img": big_img.astype(np.uint8, copy=False)}
        )[0]                                              # (1, 1576) float16
        vision_flat = vout.astype(np.float32).reshape(-1)

        # Slice the current hidden for OUR ringbuffer only; the policy slices its
        # own copy from the full vision output we hand it below.
        h0, h1 = VISION_SLICES["hidden_state"]
        hidden = vision_flat[h0:h1]                       # (512,) current frame

        # --- Policy inputs ---
        # features_buffer = 24 PAST hiddens; the policy appends `hidden` itself.
        feat_arr = np.stack(list(self._feat_q), axis=0)   # (93, 512)
        features_buffer = feat_arr[::FRAME_SKIP][np.newaxis].astype(np.float16)  # (1,24,512)

        if desire is None:
            desire = np.zeros(DESIRE_LEN, np.float32)
        self._desire_q.append(desire.astype(np.float32, copy=False))
        des_arr = np.stack(list(self._desire_q), axis=0)  # (100, 8)
        desire_pulse = des_arr.reshape(DESIRE_BUFFER_LEN, FRAME_SKIP, DESIRE_LEN) \
            .max(axis=1)[np.newaxis].astype(np.float16)    # (1,25,8)

        tc = np.asarray([traffic_convention], np.float16)  # (1,2)
        if action_t is None:
            action_t = DEFAULT_ACTION_T
        at = np.asarray([action_t], np.float16)[:, :ACTION_WIDTH]  # (1,2)

        # --- Policy (CPU) ---
        policy_flat = self.policy.run(None, {
            "features_buffer": features_buffer,
            self._vision_input: vout.astype(np.float16, copy=False),  # (1,1576)
            "desire_pulse": desire_pulse,
            "traffic_convention": tc,
            "action_t": at,
        })[0].astype(np.float32).reshape(-1)

        # Push current hidden for next frame (AFTER building the buffer, so
        # features_buffer stays strictly past).
        self._feat_q.append(hidden.astype(np.float32, copy=False))

        return vision_flat, policy_flat
