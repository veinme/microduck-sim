"""Bridge the Isaac Lab observation batch into a CPU ONNX Runtime policy."""

import numpy as np
import onnxruntime as ort
import torch


class OnnxPolicy:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        model_input, = self.session.get_inputs()
        model_output, = self.session.get_outputs()
        if (model_input.name, model_input.type, model_input.shape[-1]) != ("obs", "tensor(float)", 61):
            raise ValueError("Expected float32 'obs' with 61 features")
        if (model_output.name, model_output.type, model_output.shape[-1]) != ("actions", "tensor(float)", 14):
            raise ValueError("Expected float32 'actions' with 14 features")
        self.fixed_batch = model_input.shape[0]
        self.runtime_info = {"onnxruntime_version": ort.__version__, "providers": self.session.get_providers()}

    def __call__(self, obs):
        policy_input = obs["policy"].detach().cpu().contiguous().numpy()
        if self.fixed_batch == 1 and len(policy_input) > 1:
            actions = np.concatenate([
                self.session.run(["actions"], {"obs": row})[0] for row in policy_input[:, None, :]
            ])
        else:
            actions, = self.session.run(["actions"], {"obs": policy_input})
        return torch.from_numpy(actions).to(obs["policy"].device)

    def reset(self, dones):
        """This feedforward policy holds no recurrent state."""
