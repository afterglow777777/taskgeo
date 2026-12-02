"""Bind unchanged frozen scene/camera functions to this root's approval.

Function code objects stay unchanged. Their private globals dictionary is
copied for an independent adapter; the original module and its files are
never patched. The sole camera-policy replacement is authorization.
"""
import importlib
import sys
import types
from pathlib import Path
from parsers.frozen import OLD_STAGE, CONTRACT, load_path
from .authorization import require_native_authorization


def bind_module(module, overrides):
    namespace = dict(vars(module))
    namespace.update(overrides)
    for key, value in list(namespace.items()):
        if isinstance(value, types.FunctionType) and value.__globals__ is vars(module):
            rebound = types.FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            rebound.__kwdefaults__ = value.__kwdefaults__
            rebound.__annotations__ = value.__annotations__
            namespace[key] = rebound
    result = types.ModuleType(module.__name__ + "_paradigm_adapter")
    result.__dict__.update(namespace)
    return result


def load_native(task):
    # Native workers isolate one task per process, so legacy bare imports cannot
    # cross-pollinate push and press in a shared long-lived Python interpreter.
    if str(OLD_STAGE) not in sys.path:
        sys.path.insert(0, str(OLD_STAGE))
    if task == "press":
        reference = importlib.import_module("press_evaluation_sdk001.runtime_press")
        adapter = importlib.import_module("press_evaluation_sdk001.scene_observe_adapter")
        expected = OLD_STAGE / "press_evaluation_sdk001/runtime_press.py"
    elif task == "push":
        for directory in (CONTRACT / "physics_v2/runtime", OLD_STAGE / "push_evaluation", OLD_STAGE / "push_evaluation_sdk004"):
            sys.path.insert(0, str(directory))
        reference = load_path("_paradigm_frozen_push_scene", OLD_STAGE / "push_evaluation_sdk004/runtime_p4.py")
        adapter = reference.p4
        expected = OLD_STAGE / "push_evaluation_sdk004/runtime_p4.py"
    else:
        raise ValueError(task)
    if Path(reference.__file__).resolve() != expected.resolve():
        raise RuntimeError("wrong frozen native scene source")
    isolated = bind_module(adapter, {"require_native_authorization": require_native_authorization})
    runtime = bind_module(reference, {"p4": isolated})
    return runtime, isolated
