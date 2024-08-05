from openai_base import OpenAICompatibleLM, OpenAICompletionConfig
import platform
from urllib.parse import urljoin
import requests
import shutil
import time
import subprocess


class LlamaFileLM(OpenAICompatibleLM):

    def __init__(self, model_path, base_url=None, host="0.0.0.0", port=8000, **kwargs):
        model_name = model_path.split(".")[-1]
        if not base_url:
            base_url = "http://{host}:{port}/".format(host=host, port=port)
        
        # seperate compeletion param and llamacpp server params from kwargs
        completion_params = {}
        for k, v in kwargs.items():
            if v is not None and k in vars(OpenAICompletionConfig).keys():
                completion_params[k]=v
        super().__init__(base_url=urljoin(base_url, "/v1"), model=model_name, **completion_params)

        # determine system
        system = platform.system()
        # for windows
        if system=="Windows":
            # model_path = "".join(model_path.split(".")[:-1])+".exe"
            if not shutil.which("llamafile.exe"):
                print("Installing llamafile.exe to use llamafile as Windows has a maximum executable file size of 4GB. This is one time operation")
                subprocess.run(["curl", "-L", "-o", "llamafile.exe", "https://github.com/Mozilla-Ocho/llamafile/releases/download/0.8.12/llamafile-0.8.12"])
            subprocess.Popen([".\llamafile.exe", "-m", model_path, "--server", "--host", host, "--port", port, "--nobrowser"])

        if ((system=="Linux") or (system=="Darwin")):
            subprocess.run(["chmod", "+x", model_path])
            subprocess.run([f"./{model_path}", "--server", "--host", host, "--port", port, "--nobrowser"])
        
        server_response = requests.get(urljoin(base_url, "/health"))["status"]
        if server_response == "error":
            raise RuntimeError(f"Failed to load model from {model_path}")
        elif server_response == "loading model":
            print("Loading the model...", flush=True)
            time.sleep(5.0)

        return self
        



