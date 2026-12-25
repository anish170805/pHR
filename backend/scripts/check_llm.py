#!/usr/bin/env python
"""Diagnose LLM configuration - prints what loads, not keys."""
import sys, os
sys.path.insert(0, r'.')

from utils.config import load_llm_config

# Test 1: Gemini with flash-lite
cfg = load_llm_config().router
print("=== Test 1: Gemini flash-lite ===")
print("provider =", cfg.provider)
print("model    =", cfg.model)
print("base_url =", cfg.base_url)

try:
    from utils.config import build_chat_model
    model = build_chat_model(cfg)
    result = model.invoke("say hi")
    print("invoke result:", result.content if hasattr(result, 'content') else result)
except Exception as exc:
    print(type(exc).__name__, exc)

# Test 2: Set gemini provider explicitly
os.environ['ROUTER_PROVIDER'] = 'gemini'
os.environ['ROUTER_MODEL'] = 'gemini-3.5-flash-lite'
cfg2 = load_llm_config().router
print("\n=== Test 2: Gemini explicit provider + flash-lite ===")
print("provider =", cfg2.provider)
print("model    =", cfg2.model)
print("base_url =", cfg2.base_url)

try:
    from utils.config import build_chat_model
    model2 = build_chat_model(cfg2)
    result2 = model2.invoke("say hi")
    print("invoke result:", result2.content if hasattr(result2, 'content') else result2)
except Exception as exc:
    print(type(exc).__name__, exc)
