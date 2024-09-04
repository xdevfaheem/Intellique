from base import LM
from openai import OpenAI as OpenAIClient
from typing import Generator
from openai import OpenAIError
import time
import instructor
from instructor import Mode
from pydantic import BaseModel, Field, condecimal
from typing import List, Union, Dict, Optional

class OpenAICompletionConfig(BaseModel):
    temperature: Optional[float] = 1.0
    top_k: Optional[int] = 40
    top_p: Optional[float] = 1.0
    min_p: Optional[float] = 0.05
    n_predict: Optional[int] = -1
    n_keep: Optional[int] = 0
    stream: Optional[bool] = False
    stop: Optional[Union[List[str], str]] = None
    tfs_z: Optional[float] = 1.0
    typical_p: Optional[float] = 1.0
    repeat_penalty: Optional[float] = 1.1
    repeat_last_n: Optional[int] = 64
    penalize_nl: Optional[bool] = True
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    penalty_prompt: Optional[Union[str, List[int]]] = None
    mirostat: Optional[int] = 0
    mirostat_tau: Optional[float] = 5.0
    mirostat_eta: Optional[float] = 0.1
    grammar: Optional[str] = None
    seed: Optional[int] = None
    ignore_eos: Optional[bool] = False
    logit_bias: Optional[Dict[int, float]] = None
    n_probs: Optional[int] = 0
    image_data: Optional[List[Dict[str, Union[str, int]]]] = None
    slot_id: Optional[int] = -1
    cache_prompt: Optional[bool] = False
    system_prompt: Optional[str] = None
    logprobs: Optional[bool] = False
    top_logprobs: Optional[int] = None
    max_tokens: Optional[int] = 1024
    n: Optional[int] = 1
    response_format: Optional[Dict[str, str]] = None
    service_tier: Optional[str] = None
    tools: Optional[List[Dict[str, Union[str, Dict[str, str]]]]] = None
    tool_choice: Optional[Union[str, Dict[str, Union[str, Dict[str, str]]]]] = "auto"
    parallel_tool_calls: Optional[bool] = True
    user: Optional[str] = None


class OpenAICompatibleLM(LM):
    
    def __init__(self, api_key: str = "anything", base_url: str = "https://api.openai.com/v1", model: str = "oai-compatible-model", max_retries: int = 3, retry_delay: float = 1.0, **kwargs):
        self.client = OpenAIClient(
            api_key=api_key,
            base_url=base_url
        )
        self.instructor_client = instructor.client.from_openai(self.client, mode=Mode.JSON_SCHEMA)
        self.model = model
        self.config = OpenAICompletionConfig(**kwargs).model_dump()
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    @property
    def is_function_calling_supported(self):
        return True

    def chat(self, messages: str, **kwargs) -> str:
        
        # enable structured output
        # NOTE: using instructor for structured output support as of now.
        # need to look into `response_format` arg in llamacpp (https://github.com/abetlen/llama-cpp-python/blob/main/examples/notebooks/Multimodal.ipynb) and 
        # search for similar support for llamafile (https://github.com/Mozilla-Ocho/llamafile/discussions/528) in near future.  
        response_model=kwargs.get("response_model", None)
        if response_model and isinstance(response_model, BaseModel):
            response_model_info = self.instructor_client.chat.completions.create(
                    model=self.model,
                    response_model=response_model,
                    messages=messages,
                    max_retries=self.max_retries
                )
            return response_model_info
        
        attempt = 0
        while attempt < self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **self.config
                )
                return response.choices[0].message
            except OpenAIError as e:
                attempt += 1
                if attempt >= self.max_retries:
                    raise e
                time.sleep(self.retry_delay)

    def stream_chat(self, messages: str, **kwargs) -> Generator[str, None, None]:

        response_model=kwargs.get("response_model", None)
        if response_model:
            raise RuntimeError("Structure Output is not supported in the `stream_chat` api for openai compatible llms.")
        
        attempt = 0
        while attempt < self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    stream=True,
                    **self.config
                )
                for chunk in response:
                    if "choices" in chunk:
                        for choice in chunk["choices"]:
                            if "message" in choice:
                                yield choice["message"]
                return
            except OpenAIError as e:
                attempt += 1
                if attempt >= self.max_retries:
                    raise e
                time.sleep(self.retry_delay)