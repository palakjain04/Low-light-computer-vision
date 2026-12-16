"""python -m lowlight._runner <exit_file> <module> [args...] : run a module and record its exit code."""
import runpy
import sys
import traceback

exit_file, module, *args = sys.argv[1:]
sys.argv = [module, *args]
code = 0
try:
    runpy.run_module(module, run_name="__main__", alter_sys=True)
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
except BaseException:  # noqa: BLE001
    traceback.print_exc()
    code = 1
finally:
    open(exit_file, "w").write(str(code))
sys.exit(code)
