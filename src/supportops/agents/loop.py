from supportops.actions.models import PendingAction
from supportops.agents.models import (
    AgentFinalAnswer,
    AgentToolOutput,
)
from supportops.agents.provider import AgentProvider
from supportops.answers.models import AnswerDecision
from supportops.answers.validator import AnswerValidator
from supportops.context.builder import ContextBuilder
from supportops.prompts.builder import PromptBuilder
from supportops.tools.calls import (
    CREATE_SUPPORT_TICKET_NAME,
    validate_search_call,
    validate_ticket_call,
)
from supportops.tools.knowledge_search import KnowledgeSearchTool


class AgentLoop:
    def __init__(
        self,
        agent_provider: AgentProvider,
        search_tool: KnowledgeSearchTool,
        context_builder: ContextBuilder,
        prompt_builder: PromptBuilder,
        answer_validator: AnswerValidator,
        max_steps: int = 4,
        max_tool_calls: int = 3,
    ) -> None:
        for name, value in (
            ("max_steps", max_steps),
            ("max_tool_calls", max_tool_calls),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")

            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        self._agent_provider = agent_provider
        self._search_tool = search_tool
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._answer_validator = answer_validator
        self._max_steps = max_steps
        self._max_tool_calls = max_tool_calls

    def run(self, query: str) -> AnswerDecision | PendingAction:
        prompt = self._prompt_builder.build_agent(query=query)
        context = self._context_builder.build(hits=[])

        seen_calls: set[tuple[str, str]] = set()

        step_count = 1
        tool_call_count = 0

        step = self._agent_provider.start(prompt)

        while True:
            if isinstance(step, AgentFinalAnswer):
                return self._answer_validator.validate(
                    result=step.result,
                    context=context,
                )

            if step_count >= self._max_steps:
                return self._answer_validator.abstain(
                    reason="step_limit_reached",
                )

            if tool_call_count >= self._max_tool_calls:
                return self._answer_validator.abstain(
                    reason="tool_call_limit_reached",
                )

            if step.call.name == CREATE_SUPPORT_TICKET_NAME:
                ticket_args = validate_ticket_call(step.call)

                return PendingAction(
                    call_id=step.call.call_id,
                    arguments=ticket_args,
                )

            args = validate_search_call(
                call=step.call,
                tool=self._search_tool,
            )

            call_key = (step.call.name, args.query)
            if call_key in seen_calls:
                return self._answer_validator.abstain(
                    reason="repeated_tool_call",
                )
            seen_calls.add(call_key)

            search_result = self._search_tool.execute(args)

            tool_call_count += 1

            updated_context = self._context_builder.extend(
                context=context,
                hits=search_result.hits,
            )

            added_text = self._context_builder.get_added_text(
                previous=context,
                updated=updated_context,
            )

            context = updated_context

            output_text = added_text or "No new relevant sources are available."

            output = AgentToolOutput(
                call_id=step.call.call_id,
                output=output_text,
            )

            step = self._agent_provider.continue_with_tool_output(
                request=step,
                output=output,
            )

            step_count += 1
