from typing import List, Union, Optional

from pydantic import BaseModel

from intellique.lm.base import LM
from intellique.tools.base import  Tool
from intellique.agent.rewoo.prompts import *
from gentopia.output.base_output import BaseOutput


class Planner(BaseModel):
  
    model: LM
    examples: Union[str, List[str]] = None
    workers: List[Tool]
    # logger = logging.getLogger('application')

    def _compose_worker_description(self) -> str:
        """
        Compose the worker prompt from the workers.

        Example:
        toolname1[input]: tool1 description
        toolname2[input]: tool2 description
        """
        prompt = ""
        try:
            for worker in self.workers:
                prompt += f"{worker.name}[input]: {worker.description}\n"
        except Exception:
            raise ValueError("Worker must have a name and description.")
        return prompt

    def _compose_fewshot_prompt(self) -> str:
        if self.examples is None:
            return ""
        if isinstance(self.examples, str):
            return self.examples
        else:
            return "\n\n".join([e.strip("\n") for e in self.examples])

    def _compose_prompt(self, instruction) -> str:
        """
        Compose the prompt from template, worker description, examples and instruction.
        """
        worker_desctription = self._compose_worker_description()
        fewshot = self._compose_fewshot_prompt()
        if self.examples is not None:
            return FewShotPlannerPrompt.format(tool_description=worker_desctription, fewshot=fewshot,
                                               task=instruction)
        else:
            return ZeroShotPlannerPrompt.format(tool_description=worker_desctription, task=instruction)

    def run(self, instruction: str):

        prompt = self._compose_prompt(instruction)
        response = self.model.completion(prompt)
        if response.state == "error":
            raise ValueError("Planner failed to retrieve response from LLM")
        else:
            return response

    def stream(self, instruction: str, output: BaseOutput = BaseOutput()):
        prompt = self._compose_prompt(instruction)
        response = self.model.stream_completion(prompt)
        for i in response:
            yield i
