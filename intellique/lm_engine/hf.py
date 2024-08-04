from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextIteratorStreamer, GenerationConfig, AutoConfig
from base import LM
from threading import Thread
import torch

class HuggingFaceLM(LM):

    def __init__(self, repo_id, quantize=True, cache_dir="./", device_map="auto", device=None, stop_ids=[], **generation_configs):

        # pass device map if multi compute device
        # if running on single device, pass device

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
        
    def get_input(self, prompt):
        message = [{"role": "user", "content": prompt}]
        input = self._tokenizer.apply_chat_template(message, tools=toools, tokenize=False)
        if bos_token:
            input = bos_token+input
        if generation_token:
            input+=generation_token
        tokenized_prompt = self._tokenizer(input, return_tensors="pt").to(self._llm.device)
        return tokenized_prompt, 
        
    def completion(self, prompt, **kwargs):
        
        input_ids = self.get_input(prompt)
        with torch.no_grad():
            generation_kwargs = dict(input_ids=input_ids.input_ids, attention_mask=input_ids.attention_mask, generation_config=self.generation_config)
            output = self._llm.generate(**generation_kwargs)
            response = outputs[0][tokenized_prompt.input_ids.shape[-1]:] # cutt down prompt from response
            return self._tokenizer.decode(response, skip_special_tokens=True)

    def stream(self, prompt, **kwargs):
        input_ids = self.get_input(prompt)
        with torch.no_grad():
            generation_kwargs = dict(input_ids=input_ids.input_ids, attention_mask=input_ids.attention_mask, streamer=self.streamer, generation_config=self.generation_config)
            thread = Thread(target=self._llm.generate, kwargs=generation_kwargs)
            thread.start()
            for new_text in self.streamer:
                yield new_text
