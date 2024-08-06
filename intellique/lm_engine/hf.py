from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextIteratorStreamer, GenerationConfig, AutoConfig
from base import LM
from threading import Thread
import torch
import json
from pydantic import BaseModel
from lmformatenforcer import CharacterLevelParser, JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
from typing import Dict, List

class HuggingFaceLM(LM):

    def __init__(self, repo_id, quantize=True, cache_dir="./", device_map="auto", device=None, stop_ids=[], **generation_configs):

        # pass device map if multi compute device
        # if running on single device, pass device

        self.config = generation_configs
        self.config_keys = list(generation_configs.keys())
        self._tokenizer = AutoTokenizer.from_pretrained(repo_id, cache_dir=cache_dir)
        self.streamer = TextIteratorStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True)

        qconfig = None
        if quantize:
            qconfig = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=getattr(torch, "float16"),
                bnb_4bit_use_double_quant=True,
            )
        config = AutoConfig.from_pretrained(repo_id, cache_dir=cache_dir)
        self._llm = AutoModelForCausalLM.from_pretrained(repo_id, quantization_config=qconfig, config=config, device_map=device_map, device=device, cache_dir=cache_dir)#.to(torch.device("cuda"))
        self._llm.eval()

        terminators = [
            self._tokenizer.eos_token_id,
            *self._tokenizer.convert_tokens_to_ids(stop_ids)
        ]
        self.generation_config = GenerationConfig.from_pretrained(repo_id)
        self.generation_config.update(**dict(
            eos_token_id=terminators,
            pad_token_id=self._tokenizer.eos_token_id,
            **generation_configs
        ))
        
    def get_input(self, message):
        input = self._tokenizer.apply_chat_template(message, tools=self.tools, tokenize=False)
        if "bos_token" in self.config_keys:
            input = self.config["bos_token"] + input
        if "generation_token" in self.config_keys:
            input+= self.config["generation_token"]
        tokenized_prompt = self._tokenizer(input, return_tensors="pt").to(self._llm.device)
        return tokenized_prompt, 
        
    def chat(self, messages: List[Dict[str, str]], **kwargs):
        
        # structured output parsing
        response_model = kwargs.get("response_model", None)
        if response_model and isinstance(response_model, BaseModel):
            
            # check if the output response model schema present in the user messsage to instruct the model, if not addd it.
            assert messages[-1]["role"] == "user", "content in the last message must be from user"
            if not (schema_str:=json.dumps(response_model.model_json_schema())) in messages[-1]["content"]:
                messages[-1]["content"] += " You MUST answer using the following json schema:\n" + schema_str + "\n"
            
            # reference1: https://github.com/noamgat/lm-format-enforcer/blob/main/samples/colab_llamaindex_integration.ipynb,
            # reference2: https://github.com/run-llama/llama_index/blob/main/llama-index-legacy/llama_index/legacy/llms/huggingface.py#L276
            character_level_parser = JsonSchemaParser(response_model.model_json_schema())
            prefix_allowed_tokens_fn = build_transformers_prefix_allowed_tokens_fn(self._tokenizer, character_level_parser)
            self.generation_config["prefix_allowed_tokens_fn"]=prefix_allowed_tokens_fn

        input_ids = self.get_input(messages)
        with torch.no_grad():
            generation_kwargs = dict(input_ids=input_ids.input_ids, attention_mask=input_ids.attention_mask, generation_config=self.generation_config)
            outputs = self._llm.generate(**generation_kwargs)
            response = outputs[0][input_ids.input_ids.shape[-1]:] # cutt down prompt from response
            return self._tokenizer.decode(response, skip_special_tokens=True).strip()

    def stream_chat(self, messages: List[Dict[str, str]], **kwargs):
        
        # structured output parsing
        response_model = kwargs.get("response_model", None)
        if response_model and isinstance(response_model, BaseModel):
            
            # check if the output response model schema present in the user messsage to instruct the model, if not addd it.
            assert messages[-1]["role"] == "user", "content in the last message must be from user"
            if not (schema_str:=json.dumps(response_model.model_json_schema())) in messages[-1]["content"]:
                messages[-1]["content"] += " You MUST answer using the following json schema:\n" + schema_str + "\n"
            
            # reference1: https://github.com/noamgat/lm-format-enforcer/blob/main/samples/colab_llamaindex_integration.ipynb,
            # reference2: https://github.com/run-llama/llama_index/blob/main/llama-index-legacy/llama_index/legacy/llms/huggingface.py#L276
            character_level_parser = JsonSchemaParser(response_model.model_json_schema())
            prefix_allowed_tokens_fn = build_transformers_prefix_allowed_tokens_fn(self._tokenizer, character_level_parser)
            self.generation_config["prefix_allowed_tokens_fn"]=prefix_allowed_tokens_fn
        
        input_ids = self.get_input(messages)
        with torch.no_grad():
            generation_kwargs = dict(input_ids=input_ids.input_ids, attention_mask=input_ids.attention_mask, streamer=self.streamer, generation_config=self.generation_config)
            thread = Thread(target=self._llm.generate, kwargs=generation_kwargs)
            thread.start()
            for new_text in self.streamer:
                yield new_text