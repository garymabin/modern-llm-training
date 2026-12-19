import runpy
import sys
from pathlib import Path

llama_cpp_dir = Path.home() / "llama.cpp"
sys.path.insert(0, str(llama_cpp_dir))
sys.path.insert(1, str(llama_cpp_dir / "gguf-py"))

import conversion.base as conv_base

patched = False
for obj in vars(conv_base).values():
    if isinstance(obj, type) and "get_vocab_base_pre" in obj.__dict__:
        orig = obj.get_vocab_base_pre

        def _make_patched(fn):
            def _patched(self, tokenizer):
                try:
                    return fn(self, tokenizer)
                except NotImplementedError:
                    # Custom-trained ByteLevel(add_prefix_space=False) uses the GPT-2 regex
                    return "gpt-2"

            return _patched

        obj.get_vocab_base_pre = _make_patched(orig)
        patched = True

assert patched, "Could not locate get_vocab_base_pre in conversion.base"

script_path = str(llama_cpp_dir / "convert_hf_to_gguf.py")
sys.argv[0] = script_path
runpy.run_path(script_path, run_name="__main__")
