"""Shared ONNX sessions for the bundled matting and OCR workers."""
import os
import sys
from adapter import best_adapter

_gpu = None
ort = None
_dml = os.path.join(os.path.dirname(__file__), 'dml')


def configure(use_gpu, min_vram):
    global _gpu, ort
    if use_gpu and os.path.isfile(os.path.join(_dml, 'onnxruntime', 'capi', 'DirectML.dll')):
        adapter = best_adapter()
        if adapter and adapter['vram'] >= min_vram:
            sys.path.insert(0, _dml)
            try:
                import onnxruntime as ort
                _gpu = adapter
                return
            except (ImportError, OSError):
                for key in list(sys.modules):
                    if key == 'onnxruntime' or key.startswith('onnxruntime.'):
                        del sys.modules[key]
            finally:
                sys.path.remove(_dml)
    import onnxruntime as ort


class Session:
    def __init__(self, model):
        if ort is None:
            configure(False, 0)
        self.model = model
        self.gpu = bool(_gpu and 'DmlExecutionProvider' in ort.get_available_providers())
        if self.gpu:
            options = ort.SessionOptions()
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.log_severity_level = 3
            try:
                self.session = ort.InferenceSession(model, sess_options=options, providers=[
                    ('DmlExecutionProvider', {'device_id': _gpu['id']}), 'CPUExecutionProvider'])
                self.gpu = 'DmlExecutionProvider' in self.session.get_providers()
                return
            except Exception:
                pass
        self._cpu()

    def _cpu(self):
        self.gpu = False
        options = ort.SessionOptions()
        if 'birefnet' in os.path.basename(self.model):
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            options.intra_op_num_threads = min(8, max(1, (os.cpu_count() or 2) // 2))
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(self.model, sess_options=options, providers=['CPUExecutionProvider'])

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, outputs, inputs):
        if self.gpu:
            try:
                return self.session.run(outputs, inputs)
            except Exception:
                self._cpu()
        return self.session.run(outputs, inputs)
