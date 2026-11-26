#!/usr/bin/env python3
"""
FlashInfer mm_prefix Patch Tool
================================
Adds a `supports_mm_prefix` override to the `FlashInferBackend` class,
so multimodal models (gemma-3 / Qwen3-VL / llava) can use the FlashInfer
attention backend.

Background:
  `supports_mm_prefix` is defined in the base class `AttentionBackend`
  (`vllm/v1/attention/backend.py`) and returns `False` by default.
  `FlashInferBackend` does NOT override it, so it inherits `False` —
  which causes the mm_prefix pathway to be rejected for all FlashInfer
  users.

  What the patch does: Append a new `@classmethod supports_mm_prefix` →
  `return True` after the last method of `FlashInferBackend`.

Usage:
    python apply_patch.py              # patch (idempotent)
    python apply_patch.py --check      # report current status only
    python apply_patch.py --revert     # restore original (remove override)
    python apply_patch.py --verify     # verify immediately after patching
    python apply_patch.py --file /path/to/flashinfer.py

Idempotent: skips if already patched (detects PATCH_MARKER or AST method)
Safe:       auto-creates a .bak backup before patching
"""
import argparse
import os
import sys
import re
import shutil
from pathlib import Path

PATCH_MARKER = "GRACE-INFER:FLASHINFER_MM_PREFIX_PATCH"

# Code block inserted into FlashInferBackend class body
PATCH_BLOCK = f'''
    @classmethod
    def supports_mm_prefix(cls) -> bool:
        # {PATCH_MARKER}
        # Allow multimodal models (gemma-3 / Qwen3-VL / llava) to use FlashInfer attention.
        # Original AttentionBackend.supports_mm_prefix returns False.
        return True

'''


def find_flashinfer_backend_file():
    """Locate the flashinfer.py source file containing FlashInferBackend"""
    try:
        import vllm.v1.attention.backends.flashinfer as _fi
        import inspect
        file_path = inspect.getsourcefile(_fi.FlashInferBackend)
        if file_path and os.path.exists(file_path):
            return file_path
    except Exception:
        pass

    # fallback: search site-packages paths
    for base in sys.path:
        p = Path(base) / "vllm" / "v1" / "attention" / "backends" / "flashinfer.py"
        if p.exists():
            return str(p)
    return None


def find_flashinfer_backend_end(content):
    """Use AST + indentation to find the insertion point (char offset)
    just after the last member of FlashInferBackend."""
    import ast
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "FlashInferBackend":
            # end_lineno is the line of the last class member
            if not hasattr(node, 'end_lineno'):
                return None
            end_line_idx = node.end_lineno - 1  # 0-based

            lines = content.split('\n')
            # After end_line_idx, find the first top-level (0-indent) non-empty line.
            # All FlashInferBackend class members are 4-space indented.
            insertion_line = end_line_idx + 1  # default: right after the last member

            for i in range(end_line_idx + 1, len(lines)):
                stripped = lines[i].strip()
                if stripped and not lines[i].startswith((' ', '\t')):
                    # Top-level line → class body ended, insert before it
                    insertion_line = i
                    break
            else:
                # No top-level line reached EOF
                insertion_line = len(lines)

            # Compute char offset at insertion_line start
            pos = 0
            for i in range(insertion_line):
                pos += len(lines[i]) + 1  # +1 for '\n'
            return pos
    return None


def is_already_patched(content):
    """Check whether the file is already patched"""
    if PATCH_MARKER in content:
        return True
    # AST: check if FlashInferBackend has a supports_mm_prefix method
    import ast
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "FlashInferBackend":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "supports_mm_prefix":
                    return True
    return False


def patch_file(file_path, revert=False, check=False):
    """Apply / revert / check patch on flashinfer.py"""
    with open(file_path, "r") as f:
        content = f.read()

    if check:
        if is_already_patched(content):
            print(f"✅ Patched: {file_path}")
            return True
        else:
            print(f"❌ Not patched: {file_path}")
            return False

    if revert:
        if not is_already_patched(content):
            print(f"⚠️  Not patched, nothing to revert: {file_path}")
            return True
        # Remove PATCH_MARKER block
        new_content = re.sub(
            r"\n\s*@classmethod\s*\n\s*def supports_mm_prefix\(cls\)\s*->\s*bool:\s*\n"
            r"\s*#\s*" + re.escape(PATCH_MARKER) + r".*?\n"
            r"\s*#.*?\n"
            r"\s*return\s+True\s*\n",
            "\n",
            content,
            flags=re.DOTALL,
        )
        if new_content != content:
            with open(file_path, "w") as f:
                f.write(new_content)
            print(f"✅ Reverted: {file_path}")
        else:
            print(f"⚠️  Revert regex did not match")
        return True

    # patch
    if is_already_patched(content):
        print(f"⚠️  Already patched, skipping: {file_path}")
        return True

    # 1. backup
    backup_path = file_path + ".bak"
    shutil.copy2(file_path, backup_path)
    print(f"📄 Backup: {backup_path}")

    # 2. find FlashInferBackend insertion point
    end = find_flashinfer_backend_end(content)
    if end is None:
        print(f"❌ AST could not locate FlashInferBackend class")
        return False

    # 3. insert patch block (4-space indent, already correct)
    patch_block_indented = PATCH_BLOCK
    new_content = content[:end] + patch_block_indented + content[end:]

    with open(file_path, "w") as f:
        f.write(new_content)

    print(f"✅ Patched: {file_path}")
    return True


def verify():
    """Verify that the patch is in effect"""
    try:
        import vllm.v1.attention.backends.flashinfer as _fi
        result = _fi.FlashInferBackend.supports_mm_prefix()
        if result:
            print(f"✅ Verified: FlashInferBackend.supports_mm_prefix() = True")
        else:
            print(f"❌ FAILED: supports_mm_prefix() = {result} (expected True)")
        return result
    except Exception as e:
        print(f"❌ Verification error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="FlashInfer mm_prefix patch tool — grace-infer"
    )
    parser.add_argument("--revert", action="store_true", help="Revert patch")
    parser.add_argument("--check", action="store_true", help="Check status only")
    parser.add_argument("--verify", action="store_true", help="Verify immediately after patching")
    parser.add_argument("--file", default=None, help="Path to flashinfer.py (auto-detected if omitted)")
    args = parser.parse_args()

    file_path = args.file or find_flashinfer_backend_file()
    if not file_path:
        print("❌ Could not locate flashinfer.py")
        sys.exit(1)
    print(f"🎯 Target: {file_path}")

    ok = patch_file(file_path, revert=args.revert, check=args.check)

    # Run verify after apply or explicit --verify
    if ok and not args.check and (args.verify or not args.revert):
        verify()


if __name__ == "__main__":
    main()
