"""
Patches NeMo Speech's FP8 audio encoder (nemo/collections/speechlm2/vllm/salm/fp8_encoder.py) to run on GPUs
without FP8 tensor cores (compute capability < 8.9, e.g. A100). There, CUTLASS's FP8 GEMM fails with
"cutlass_scaled_mm_sm80_epilogue"; the patch dequantizes each FP8 encoder weight to the activation dtype once and
uses a plain linear layer instead. vLLM itself already runs the LLM's FP8 layers on Ampere with Marlin kernels.

    python patch_fp8_encoder_ampere.py /data/caster-yap-cost/nemo-speech
"""
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "nemo/collections/speechlm2/vllm/salm/fp8_encoder.py"
src = path.read_text()
marker = "# Ampere fallback (caster-yap-cost patch)"
if marker in src:
    print("already patched")
    sys.exit(0)

old = '''        import vllm._custom_ops as ops

        out_shape = (*x.shape[:-1], self.out_features)'''
new = f'''        import vllm._custom_ops as ops

        {marker}: no FP8 tensor cores below sm89, so dequantize the weight once
        if torch.cuda.get_device_capability(x.device) < (8, 9):
            if getattr(self, "_dequantized_weight", None) is None or self._dequantized_weight.dtype != x.dtype:
                self._dequantized_weight = (self.weight.to(torch.float32) * self.weight_scale).to(x.dtype)
            return torch.nn.functional.linear(x, self._dequantized_weight, self.bias)

        out_shape = (*x.shape[:-1], self.out_features)'''
assert src.count(old) == 1, "forward() changed upstream; patch needs updating"
path.write_text(src.replace(old, new))
print(f"patched {path}")
