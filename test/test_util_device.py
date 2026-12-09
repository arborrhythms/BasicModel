"""Unit tests for device auto-detection sanity checks."""

import os
import subprocess
import sys
import unittest
from unittest import mock
import warnings

_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import util


class TestCudaSanityChecks(unittest.TestCase):
    def test_cpu_default_does_not_interpose_a_python_device_mode(self):
        from torch.overrides import _get_current_function_mode_stack
        from torch.utils._device import DeviceContext
        previous = str(util.TheDevice.get())
        try:
            util.init_device('cpu')
            self.assertEqual(util.torch.zeros(2).device.type, 'cpu')
            self.assertFalse(any(isinstance(mode, DeviceContext)
                                 for mode in _get_current_function_mode_stack()))
        finally:
            util.init_device(previous)

    def setUp(self):
        util._visible_nvidia_gpu_present.cache_clear()
        util._warn_if_cuda_unavailable_but_nvidia_visible.cache_clear()

    def tearDown(self):
        util._visible_nvidia_gpu_present.cache_clear()
        util._warn_if_cuda_unavailable_but_nvidia_visible.cache_clear()

    @mock.patch("util.platform.system", return_value="Linux")
    @mock.patch("util.os.path.exists", return_value=False)
    @mock.patch("util.shutil.which", return_value="/usr/bin/nvidia-smi")
    @mock.patch("util.subprocess.run")
    def test_visible_nvidia_gpu_present_via_nvidia_smi(
        self, run_mock, which_mock, exists_mock, system_mock
    ):
        run_mock.return_value = subprocess.CompletedProcess(
            args=["nvidia-smi", "-L"],
            returncode=0,
            stdout="GPU 0: Test GPU (UUID: GPU-123)\n",
            stderr="",
        )
        self.assertTrue(util._visible_nvidia_gpu_present())

    @mock.patch("util.platform.system", return_value="Linux")
    @mock.patch("util.torch.cuda.is_available", return_value=False)
    @mock.patch("util._visible_nvidia_gpu_present", return_value=True)
    def test_warns_when_nvidia_visible_but_cuda_unavailable(
        self, gpu_mock, cuda_mock, system_mock
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            util._warn_if_cuda_unavailable_but_nvidia_visible()
        self.assertEqual(len(caught), 1)
        self.assertIn("torch.cuda.is_available() is False", str(caught[0].message))

    @mock.patch.dict(os.environ, {"BASICMODEL_DEVICE": "cpu"}, clear=False)
    @mock.patch("util._warn_if_cuda_unavailable_but_nvidia_visible")
    def test_auto_device_cpu_override_skips_cuda_sanity(self, warn_mock):
        self.assertEqual(str(util.auto_device()), "cpu")
        warn_mock.assert_not_called()

    @mock.patch.dict(os.environ, {}, clear=False)
    @mock.patch("util._warn_if_cuda_unavailable_but_nvidia_visible")
    @mock.patch("util.torch.backends.mps.is_available", return_value=False)
    @mock.patch("util.torch.cuda.is_available", return_value=False)
    def test_auto_device_warns_before_cpu_fallback(
        self, cuda_mock, mps_mock, warn_mock
    ):
        previous = os.environ.pop("BASICMODEL_DEVICE", None)
        try:
            self.assertEqual(str(util.auto_device()), "cpu")
        finally:
            if previous is not None:
                os.environ["BASICMODEL_DEVICE"] = previous
        warn_mock.assert_called_once()

    @mock.patch.dict(os.environ, {}, clear=False)
    @mock.patch("util.resolve_device", return_value="mps")
    def test_auto_device_default_delegates_to_resolve_device(self, resolve_mock):
        previous = os.environ.pop("BASICMODEL_DEVICE", None)
        try:
            self.assertEqual(str(util.auto_device()), "mps")
        finally:
            if previous is not None:
                os.environ["BASICMODEL_DEVICE"] = previous
        resolve_mock.assert_called_once_with("gpu")

    @mock.patch("util.torch.backends.mps.is_available", return_value=True)
    @mock.patch("util.torch.cuda.is_available", return_value=False)
    @mock.patch("util._warn_if_cuda_unavailable_but_nvidia_visible")
    def test_resolve_device_gpu_falls_back_to_mps(
        self, warn_mock, cuda_mock, mps_mock
    ):
        self.assertEqual(str(util.resolve_device("gpu")), "mps")
        warn_mock.assert_called_once()

    @mock.patch("util.torch.cuda.is_available", return_value=False)
    @mock.patch("util._warn_if_cuda_unavailable_but_nvidia_visible")
    def test_resolve_device_cuda_unavailable_raises(
        self, warn_mock, cuda_mock
    ):
        with self.assertRaises(ValueError) as ctx:
            util.resolve_device("cuda")
        self.assertIn("CUDA is not available", str(ctx.exception))
        warn_mock.assert_called_once()

    @mock.patch("util.torch.backends.mps.is_available", return_value=False)
    def test_resolve_device_mps_unavailable_raises(self, mps_mock):
        with self.assertRaises(ValueError) as ctx:
            util.resolve_device("mps")
        self.assertIn("MPS is not available", str(ctx.exception))

    @mock.patch("util.torch.cuda.is_available", return_value=True)
    def test_resolve_device_cuda_index(self, cuda_mock):
        self.assertEqual(str(util.resolve_device("cuda:1")), "cuda:1")

    def test_resolve_device_invalid_name_raises(self):
        with self.assertRaises(ValueError) as ctx:
            util.resolve_device("definitely-not-a-device")
        self.assertIn("Unknown device override", str(ctx.exception))

    def test_rewrite_inductor_cmd_line_quotes_spacey_prefix(self):
        cmd = "-I/Users/test/Library/Mobile Documents/proj/include -L/Users/test/Library/Mobile Documents/proj/lib"
        prefix = "/Users/test/Library/Mobile Documents/proj"
        rewritten = util._rewrite_inductor_cmd_line(cmd, (prefix,))
        self.assertIn(f'-I"{prefix}"/include', rewritten)
        self.assertIn(f'-L"{prefix}"/lib', rewritten)

    @mock.patch.dict(
        os.environ,
        {"BASICMODEL_DEVICE": "mps", "MODEL_COMPILE_MODE": ""},
        clear=False,
    )
    @mock.patch("util.resolve_device", return_value="mps")
    def test_auto_compile_mode_autotunes_mps_from_torch_2_14(self, resolve_mock):
        with mock.patch.object(util.torch, "__version__", "2.13.0"):
            self.assertEqual(util.auto_compile_mode(), "default")
        with mock.patch.object(util.torch, "__version__", "2.14.0"):
            self.assertEqual(util.auto_compile_mode(), "max-autotune")
        resolve_mock.assert_called_with("mps")

    @mock.patch.dict(
        os.environ,
        {"BASICMODEL_DEVICE": "mps", "MODEL_COMPILE_MODE": "max-autotune"},
        clear=False,
    )
    def test_auto_compile_mode_honors_explicit_mps_override(self):
        self.assertEqual(util.auto_compile_mode(), "max-autotune")

    def test_effective_compile_mode_version_gates_mps_workaround(self):
        with mock.patch.object(util.torch, "__version__", "2.12.1"):
            self.assertEqual(
                util._effective_compile_mode("max-autotune", "mps"),
                "max-autotune-no-cudagraphs",
            )
            self.assertEqual(
                util._effective_compile_mode("reduce-overhead", "mps"),
                "default",
            )
        with mock.patch.object(
                util.torch, "__version__", "2.14.0.dev20260723"):
            self.assertEqual(
                util._effective_compile_mode("max-autotune", "mps"),
                "max-autotune",
            )
            self.assertEqual(
                util._effective_compile_mode("reduce-overhead", "mps"),
                "reduce-overhead",
            )
        self.assertEqual(
            util._effective_compile_mode("max-autotune", "cuda"),
            "max-autotune",
        )
        self.assertEqual(
            util._effective_compile_mode("reduce-overhead", "cuda:1"),
            "reduce-overhead",
        )

    @mock.patch("util._patch_inductor_paths")
    @mock.patch("util.torch.compile")
    def test_compile_tries_successive_backends(self, compile_mock, patch_mock):
        # The default MODEL_COMPILE is "none" (skip compilation) for the
        # GB10 training regime; this test exercises the auto-cycling
        # path explicitly. Pin the mode too so the assertEqual below
        # doesn't depend on the env-driven default.
        prior_backend = util.TheCompileBackend
        prior_mode = util.TheCompileMode
        util.init_compile_backend("auto")
        util.init_compile_mode("max-autotune")
        try:
            def model(value):
                return value + 1

            sentinel = object()
            def eager_backend(value):
                return sentinel

            def _compile_side_effect(model_arg, backend=None, mode=None,
                                     fullgraph=False, **_):
                # ``util.compile`` passes ``fullgraph`` through to
                # ``torch.compile``; accept and ignore it here so the
                # side_effect signature doesn't TypeError on the extra
                # keyword and silently fall through to the eager
                # fallback (which previously broke this test).
                self.assertEqual(mode, "max-autotune")
                if backend == "inductor":
                    raise RuntimeError("inductor failed")
                if backend == "eager":
                    return eager_backend
                raise AssertionError(f"Unexpected backend {backend}")

            compile_mock.side_effect = _compile_side_effect
            result = util.compile(model, verbose=False)
            self.assertIs(result.__wrapped__, eager_backend)
            self.assertIs(result(2), sentinel)
            self.assertEqual(
                [call.kwargs["backend"] for call in compile_mock.call_args_list],
                ["inductor", "eager"],
            )
            patch_mock.assert_called_once()
        finally:
            util.init_compile_backend(prior_backend)
            util.init_compile_mode(prior_mode)

    @mock.patch("util._patch_inductor_paths")
    @mock.patch("util.torch.compile")
    def test_compile_returns_original_model_if_all_backends_fail(self, compile_mock, patch_mock):
        prior_backend = util.TheCompileBackend
        util.init_compile_backend("auto")
        try:
            model = object()
            compile_mock.side_effect = RuntimeError("all backends failed")
            result = util.compile(model, verbose=False)
            self.assertIs(result, model)
            self.assertEqual(
                [call.kwargs["backend"] for call in compile_mock.call_args_list],
                ["inductor", "eager", "aot_eager"],
            )
            patch_mock.assert_called_once()
        finally:
            util.init_compile_backend(prior_backend)

    @mock.patch("util._patch_inductor_paths")
    @mock.patch("util.torch.compile", side_effect=lambda model, **_: model)
    def test_compile_keeps_per_code_cache_limits_without_admitting_growth(
        self, compile_mock, patch_mock
    ):
        prior_backend = util.TheCompileBackend
        prior_limit = util.torch._dynamo.config.recompile_limit
        prior_accumulated = util.torch._dynamo.config.accumulated_recompile_limit
        util.init_compile_backend("eager")
        util.torch._dynamo.config.recompile_limit = 8
        try:
            def model(value):
                return value + 1
            guarded = util.compile(model, verbose=False)
            self.assertIsNot(guarded, model)
            self.assertEqual(guarded(2), 3)
            self.assertGreaterEqual(
                util.torch._dynamo.config.recompile_limit, 64)
            self.assertEqual(util.torch._dynamo.config.accumulated_recompile_limit, prior_accumulated)
            compile_mock.assert_called_once()
            patch_mock.assert_called_once()
        finally:
            util.torch._dynamo.config.recompile_limit = prior_limit
            util.init_compile_backend(prior_backend)

    def test_read_model_amp_defaults_to_bf16(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(util._read_model_amp(), "bf16")
        with mock.patch.dict(os.environ, {"MODEL_AMP": ""}, clear=False):
            self.assertEqual(util._read_model_amp(), "bf16")
        for raw in ("off", "0", "false", "none", "no"):
            with mock.patch.dict(os.environ, {"MODEL_AMP": raw}, clear=False):
                self.assertEqual(util._read_model_amp(), "off")
        for raw in ("bf16", "fp16"):
            with mock.patch.dict(os.environ, {"MODEL_AMP": raw}, clear=False):
                self.assertEqual(util._read_model_amp(), raw)
        with mock.patch.dict(os.environ, {"MODEL_AMP": "fp8"}, clear=False):
            with self.assertRaises(ValueError):
                util._read_model_amp()


if __name__ == "__main__":
    unittest.main()
