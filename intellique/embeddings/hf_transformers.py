import torch
from torch import Tensor
import torch.nn.functional as F
import numpy as np
from tqdm.auto import trange
from transformers import AutoModel, AutoTokenizer
from sentence_transformers import SimilarityFunction
from sentence_transformers.quantization import quantize_embeddings
from typing import Dict
import importlib
import logging
import sys
from base import Embedder


POOLING_MODES = (
    "cls",
    "lasttoken",
    "max",
    "mean",
    "mean_sqrt_len_tokens",
    "weightedmean",
)


logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    datefmt='%d-%m-%Y %H:%M:%S',
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)
type_checks = {
        "torch": torch.Tensor,
        "numpy": np.ndarray,
        "list": list
    }

class HFEmbedding(Embedder):

    def __init__(self,
                model="mixedbread-ai/mxbai-embed-large-v1",
                cache_dir="./",
                sim_fn="cosine",
                max_seq_length=None,
                device_map="auto",
                device=None,
                pooling_strategy=["cls"],
                truncate_dim=None,
                batch_size=4,
                progress_bar=False,
                normalize=True,
                precision=None,
                include_prompt=True,
                prompt=None,
                return_type="torch",
                model_kwargs={},
                tokenizer_kwargs={}
            ):
        # sim_fn: 'cosine', 'dot', 'euclidean', 'manhattan'

        try:
            from transformers import AutoModel, AutoTokenizer
            self._torch = importlib.import_module("torch")

            # set device
            # if device == "auto":
            #     self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # else:
            #     self.device = torch.device(device)

            assert not (device_map and device), "Both device_map and device should not be passed, pass either one"

            # initialised tokenizer, model, similarity function
            self._tokenizer = AutoTokenizer.from_pretrained(model, **tokenizer_kwargs)
            self._model = AutoModel.from_pretrained(model, cache_dir=cache_dir, device_map=device_map, **model_kwargs)
            if device:
                self._model.to(device)
            self.similarity_fn = SimilarityFunction.to_similarity_fn(sim_fn)

        except ImportError:
            raise ValueError(
                "The transformers and/or pytorch python package is not installed. Please install it with "
                "`pip install transformers` or `pip install torch`"
            )

        if max_seq_length is None:
            if (
                hasattr(self._model, "config")
                and hasattr(self._model.config, "max_position_embeddings")
                and hasattr(self._tokenizer, "model_max_length")
            ):
                max_seq_length = min(self._model.config.max_position_embeddings, self._tokenizer.model_max_length)
        self.max_seq_length = max_seq_length
        self.pool_stg = pooling_strategy
        self.truncate_dim = truncate_dim
        self.pooling_out_dim = len(pooling_strategy) * self._model.config.hidden_size

        self.batch_size = batch_size
        self.progress_bar = progress_bar
        self.normalize = normalize
        self.precision = precision
        self.include_prompt = include_prompt
        self.prompt = prompt
        self.return_type = return_type

        logging.info("Model's max length is {}".format(self._model.config.max_position_embeddings))
        logging.info("Embedding Dimension of the model: {}".format(self.pooling_out_dim))
        logging.info("Model initialised on {}".format(self._model.device))

    def get_similarity(self, embedding1, embedding2):

        similarity_score = self.similarity_fn(embedding1, embedding2)
        if (similarity_score.numel() == 1):
            score = round(similarity_score.item(), 4)
        else:
            score = [round(s, 4) for s in similarity_score.tolist()[0]]
        return score

    def pooling_function(
            self,
            token_embeddings: Tensor,
            attention_mask: Tensor,
            strategies: str = ['cls'],
            include_prompt: bool = True,
            prompt_length: int = 0
    ) -> Tensor:
        """
        Perform pooling on the token embeddings according to the specified strategy.

        Args:
            token_embeddings: Tensor of token embeddings of shape (batch_size, seq_length, embedding_dim)
            attention_mask: Tensor of attention masks of shape (batch_size, seq_length)
            strategy: Pooling strategy to use ('cls', 'max', 'mean', 'mean_sqrt_len', 'weightedmean', 'lasttoken')
            include_prompt: Whether to include the prompt part in the attention mask
            prompt_length: Length of the prompt to be excluded from the attention mask

        Returns:
            A tensor of pooled embeddings of shape (batch_size, embedding_dim)
        """
        if not include_prompt and prompt_length > 0:
            attention_mask[:, :prompt_length] = 0

        out_vectors = []
        for strategy in strategies:
            strategy = strategy.lower()

            if strategy == 'cls':
                output = token_embeddings[:, 0]
                out_vectors.append(output)

            elif strategy == 'max':
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
                token_embeddings[input_mask_expanded == 0] = -1e9  # Set padding tokens to large negative value
                output = torch.max(token_embeddings, 1)[0]
                out_vectors.append(output)

            elif strategy == 'mean' or strategy == "mean_sqrt_len":
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = input_mask_expanded.sum(1).clamp(min=1e-9)
                if strategy == "mean":
                    output = sum_embeddings / sum_mask
                else:
                    output = sum_embeddings / torch.sqrt(sum_mask)
                out_vectors.append(output)

            elif strategy == 'weightedmean':
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
                weights = torch.arange(start=1, end=token_embeddings.shape[1] + 1).unsqueeze(0).unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype).to(token_embeddings.device)
                input_mask_expanded = input_mask_expanded * weights
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = input_mask_expanded.sum(1).clamp(min=1e-9)
                output = sum_embeddings / sum_mask
                out_vectors.append(output)

            elif strategy == 'lasttoken':
                seq_len = token_embeddings.shape[1]
                values, indices = attention_mask.flip(1).max(1)
                indices = torch.where(values == 0, seq_len - 1, indices)
                gather_indices = seq_len - indices - 1
                gather_indices = gather_indices.unsqueeze(-1).repeat(1, token_embeddings.shape[2]).unsqueeze(1)
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
                output = torch.gather(token_embeddings * input_mask_expanded, 1, gather_indices).squeeze(dim=1)
                out_vectors.append(output)

            else:
                raise ValueError(
                    f"Invalid pooling strategy: {strategy}. Valid pooling modes are: {POOLING_MODES}"
                    )
        return torch.cat(out_vectors, 1)

    def _validate_input(self, input):

        if isinstance(input, str):
            return [input]
        elif all(isinstance(item, str) for item in input):
            return input
        else:
            raise ValueError(f"Unsupported input type. {self.__class__}.__call__() method only support string or list of string. But got {type(input)}")

    def tokenize(self, input_batch):
        to_tokenize = [[s.strip() for s in input_batch]]

        output = self._tokenizer(
            *to_tokenize,
            max_length=self.max_seq_length,
            padding=True,
            truncation="longest_first",
            return_tensors="pt"
        )
        return output


    def embed(self, input):
        # validate input
        inputs = self._validate_input(input)

        # add prompt and strip prompt in input when pooling if prompt is passed.
        prompt_len=0
        if self.prompt is not None:
            inputs = [self.prompt + input for input in inputs]

            # Some models (e.g. INSTRUCTOR, GRIT) require removing the prompt before pooling
            # Tracking the prompt length allow us to remove the prompt during pooling
            tokenized_prompt = self.tokenize([self.prompt])
            if "input_ids" in tokenized_prompt:
                prompt_len = tokenized_prompt["input_ids"].shape[-1] - 1

        # embedding process start
        total_embeddings = []
        for start_index in trange(0, len(inputs), self.batch_size, desc="Batches", disable=not self.progress_bar):

            # get batch
            input_batch = inputs[start_index: self.batch_size+start_index]

            # tokenize
            tokenized_inputs = self.tokenize(input_batch)

            # move tensor to device
            for k, v in tokenized_inputs.items():
                if isinstance(v, Tensor):
                    tokenized_inputs[k] = v.to(self._model.device)

            with self._torch.no_grad():

                # forward through model
                output_states = self._model(**tokenized_inputs, return_dict=True)
                output_tokens = output_states.last_hidden_state

                # pool, truncate and normalize
                embeddings = self.pooling_function(token_embeddings=output_tokens, attention_mask=tokenized_inputs["attention_mask"], strategies=self.pool_stg, include_prompt=self.include_prompt, prompt_length=prompt_len)
                embeddings = embeddings[..., :self.truncate_dim].detach()
                if self.normalize:
                    embeddings = F.normalize(embeddings, p=2, dim=1)
                total_embeddings.extend(embeddings)

        # quantize embeddings
        if self.precision and (self.precision != "float32"):
            total_embeddings = quantize_embeddings(total_embeddings, self.precision)

        # cast to return type passed
        if len(total_embeddings):
            if self.return_type == "torch":
                out = torch.stack(total_embeddings)
            elif self.return_type == "numpy":
                out = torch.stack(total_embeddings).detach().cpu().resolve_conj().resolve_neg().numpy()
            elif self.return_type == "list":
                out = [embedding.tolist() for embedding in total_embeddings]
            else:
                raise ValueError("Unsupported return type! {} only supports any one of the following type: ['torch', 'numpy', 'list']. But got {}".format(self.__class__, self.return_type))

            # Assert the type of out matches the return_type
            assert isinstance(out, type_checks[self.return_type]), f"Expected type {type_checks[self.return_type]} but got {type(out)}"
        else:
            raise ValueError("No embeddings generated! make sure you passed a valid input")

        return out
