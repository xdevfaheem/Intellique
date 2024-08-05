from base import LM
from openai import OpenAI as OpenAIClient
from typing import Generator
from openai import OpenAIError
import time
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
    
    def __init__(self, api_key: str = "sk-xxx", base_url: str = "https://api.openai.com/v1", model: str = "text-davinci-003", max_retries: int = 3, retry_delay: float = 1.0, **kwargs):
        self.client = OpenAIClient(
            api_key=api_key,
            base_url=base_url
        )
        self.model = model
        self.config = OpenAICompletionConfig(**kwargs).model_dump()
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def completion(self, prompt: str) -> str:
        attempt = 0
        while attempt < self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_tokens,
                    **self.config
                )
                return response.choices[0].message['content'].strip()
            except OpenAIError as e:
                attempt += 1
                if attempt >= self.max_retries:
                    raise e
                time.sleep(self.retry_delay)

    def stream_completion(self, prompt: str) -> Generator[str, None, None]:
        attempt = 0
        while attempt < self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                    **self.config
                )
                for chunk in response:
                    if "choices" in chunk:
                        for choice in chunk["choices"]:
                            if "message" in choice:
                                yield choice["message"]["content"]
                return
            except OpenAIError as e:
                attempt += 1
                if attempt >= self.max_retries:
                    raise e
                time.sleep(self.retry_delay)