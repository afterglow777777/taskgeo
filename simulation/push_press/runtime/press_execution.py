"""Unchanged frozen press execute code, with private optional RGB export.

Only this copied function namespace sees an imageio writer proxy. Neither
frozen modules, imageio itself nor process-wide builtins are monkeypatched.
All physics/feedback/contact/trace instructions are the frozen code object.
"""
import builtins
import types
from .recording import ExecutionFrames


def execute(args,job,context,reference):
    original=reference.execute
    namespace=dict(original.__globals__)
    builtin_namespace=dict(vars(builtins))
    actual_import=builtins.__import__
    writer=ExecutionFrames(args,job,context)

    def private_import(name,globals=None,locals=None,fromlist=(),level=0):
        if name=="imageio.v2" and level==0:
            actual=actual_import(name,globals,locals,fromlist,level)
            root=types.ModuleType("imageio");root.__dict__.update(vars(actual))
            actual_v2=actual_import("imageio.v2",globals,locals,["get_writer"],0)
            proxy=types.ModuleType("imageio.v2");proxy.__dict__.update(vars(actual_v2))
            proxy.get_writer=lambda *unused,**kwargs:writer
            root.v2=proxy
            return proxy if fromlist else root
        return actual_import(name,globals,locals,fromlist,level)

    builtin_namespace["__import__"]=private_import
    namespace["__builtins__"]=builtin_namespace
    adapted=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    adapted.__kwdefaults__=original.__kwdefaults__
    return adapted(args,job,context)
