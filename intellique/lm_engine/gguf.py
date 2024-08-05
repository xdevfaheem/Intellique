from openai_base import OpenAICompatibleLM, OpenAICompletionConfig
from llama_cpp.server import ModelSettings, ServerSettings
import os
import subprocess


class GGUFLM(OpenAICompatibleLM):

    def __init__(self, model_path, host="0.0.0.0", port=8000, **kwargs):
        model_name = model_path.split(".")[-1]
        base_url = "http://{host}:{port}".format(host=host, port=port)
        
        # seperate compeletion param and llamacpp server params from kwargs
        completion_params = {}
        for k, v in kwargs.items():
            if v is not None and k in vars(OpenAICompletionConfig).keys():
                completion_params[k]=v
            elif (v is not None and ((k in vars(ModelSettings).keys()) or (k in vars(ServerSettings).keys()))):
            # set these kwargs as environ var to be used by llamacpp server
                os.environ[k.upper()]=v
        super().__init__(base_url=base_url, model=model_name, **completion_params)

        # initialise llamacpp server
        subprocess.Popen(["python3", "-m", "llama_cpp.server", "--model", model_path])

        return self



