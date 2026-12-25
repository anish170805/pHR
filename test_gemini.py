#!/usr/bin/env python
import os, sys
os.chdir(r'D:\pHR\backend')
sys.path.insert(0, '.')

os.environ['ROUTER_PROVIDER'] = 'gemini'
os.environ['ROUTER_MODEL'] = 'gemini-3.5-flash'
os.environ['PRIMARY_LLM_PROVIDER'] = 'gemini'  
os.environ['PRIMARY_LLM_MODEL'] = 'gemini-3.5-flash'
os.environ['FALLBACK_LLM_PROVIDER'] = 'gemini'
os.environ['FALLBACK_LLM_MODEL'] = 'gemini-3.5-flash'

from utils.config import get_router_llm
from langchain_core.messages import HumanMessage

llm = get_router_llm()
messages = [
    HumanMessage('How many casual leaves do I have?'),
]

try:
    result = llm.invoke(messages)
    print('Router result:', result.content if hasattr(result, 'content') else result)
except Exception as e:
    print(f'Error: {type(e).__name__}: {e}')
    import traceback
    traceback.print_exc()
