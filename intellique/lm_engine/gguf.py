from openai_base import OpenAICompatibleLM, OpenAICompletionConfig
from llama_cpp.server import ModelSettings, ServerSettings
import os
from urllib.parse import urljoin
import subprocess


class GGUFLM(OpenAICompatibleLM):

    """
    NOTE: pass hf_model_repo_id and chat format as hf-autotokenizer to apply correct chat template for messages, Also desired host and port
    refer: https://llama-cpp-python.readthedocs.io/en/latest/server/#server-options-reference, this to know about all server settings
    """

    def __init__(self, model_path, host="0.0.0.0", port=8000, **kwargs):
        model_name = model_path.split(".")[-1]
        base_url = "http://{host}:{port}".format(host=host, port=port)
        
        # seperate compeletion param and llamacpp server params from kwargs
        completion_params = {}
        server_params = {}
        for k, v in kwargs.items():
            if v is not None and k in vars(OpenAICompletionConfig).keys():
                completion_params[k]=v
            elif (v is not None and ((k in vars(ModelSettings).keys()) or (k in vars(ServerSettings).keys()))):
            # set these kwargs as environ var to be used by llamacpp server
                server_params[k]=v

        super().__init__(base_url=urljoin(base_url, "/v1"), model=model_name, **completion_params)

        # initialise llamacpp server
        cli_args = [f"--{k}={v}"  for k, v in server_params.items()]
        subprocess.Popen(["python3", "-m", "llama_cpp.server", f"--model={model_path}", *cli_args])

        return self



