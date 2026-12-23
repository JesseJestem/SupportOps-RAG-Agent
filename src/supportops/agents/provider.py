from typing import Protocol

from supportops.agents.models import AgentStep, AgentToolOutput, AgentToolRequest
from supportops.prompts.models import PromptResult


class AgentProvider(Protocol):
    def start(self, prompt: PromptResult) -> AgentStep: ...
    def continue_with_tool_output(
        self,
        request: AgentToolRequest,
        output: AgentToolOutput,
    ) -> AgentStep: ...
