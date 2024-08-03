import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class ReRanker:

    def __init__(self, model='BAAI/bge-reranker-v2-minicpm-layerwise', cache_dir="", device_map="auto", device=None, prompt=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, cache_dir=cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map=device_map, cache_dir=cache_dir)
        if device:
            self.model.to(device)
        self.model.eval()
        self.prompt = prompt
        self.max_len=self.model.config.max_position_embeddings

    def get_inputs(self, pairs, tokenizer, prompt=None, max_length=1024):
        if prompt is None:
            prompt = "Given a query A and a passage B, determine whether the passage contains an answer to the query by providing a prediction of either 'Yes' or 'No'."
        sep = "\n"
        prompt_inputs = self.tokenizer(prompt,
                                return_tensors=None,
                                add_special_tokens=False)['input_ids']
        sep_inputs = self.tokenizer(sep,
                            return_tensors=None,
                            add_special_tokens=False)['input_ids']
        inputs = []
        for query, passage in pairs:
            query_inputs = self.tokenizer(f'A: {query}',
                                return_tensors=None,
                                add_special_tokens=False,
                                max_length=max_length * 3 // 4,
                                truncation=True
                            )
            passage_inputs = self.tokenizer(f'B: {passage}',
                                return_tensors=None,
                                add_special_tokens=False,
                                max_length=max_length,
                                truncation=True
                            )
            item = self.tokenizer.prepare_for_model(
                [self.tokenizer.bos_token_id] + query_inputs['input_ids'],
                sep_inputs + passage_inputs['input_ids'],
                truncation='only_second',
                max_length=max_length,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
                add_special_tokens=False
            )
            item['input_ids'] = item['input_ids'] + sep_inputs + prompt_inputs
            item['attention_mask'] = [1] * len(item['input_ids'])
            inputs.append(item)
        return self.tokenizer.pad(
                inputs,
                padding=True,
                max_length=max_length + len(sep_inputs) + len(prompt_inputs),
                pad_to_multiple_of=8,
                return_tensors='pt'
        )

    def rerank(self, pairs):

        # model call
        with torch.no_grad():
            inputs = self.get_inputs(pairs, self.tokenizer, self.prompt, self.max_len).to(self.model.device)
            all_scores = self.model(**inputs, return_dict=True, cutoff_layers=[28])
            all_scores = [scores[:, -1].view(-1, ).float() for scores in all_scores[0]]

        # score processing
        _passages = [pair[1] for pair in pairs]
        scores = all_scores[0].tolist()
        sent_scores = [(passage, score) for passage, score in zip(_passages, scores)]
        reranked_docs = sorted(sent_scores, key=lambda x: x[1], reverse=True)
        reranked_passages = [reranked_doc[0] for reranked_doc in reranked_docs]

        return reranked_passages
