import type { ModelMessage, ToolContent } from 'ai';
import { AiConfigurationError } from '../errors/ai.errors.js';

/** What the model is told of a call the person never answered. */
const UNANSWERED = 'The person did not approve the call.';

/**
 * The conversation with every approval request settled. A request the person passed over, by writing something else, is
 * denied: `ai` rejects a conversation with a tool call that has no result. A conversation that ends with an open
 * request throws, before any approved call runs: `ai` would run the approved ones first, and reject it after.
 */
export function settleApprovals(messages: readonly ModelMessage[]): ModelMessage[] {
  const settled: ModelMessage[] = [];
  for (let index = 0; index < messages.length; index++) {
    const message = messages[index]!;
    settled.push(message);
    if (message.role !== 'assistant' || typeof message.content === 'string') {
      continue;
    }
    // The answers and results of a message's calls are in the tool messages right after it: ids may repeat later on.
    const answers: ToolContent = [];
    for (let next = messages[index + 1]; next?.role === 'tool'; next = messages[index + 1]) {
      settled.push(next);
      answers.push(...next.content);
      index++;
    }
    const open = openCalls(message.content, answers);
    if (index === messages.length - 1) {
      const unanswered = open.filter((call) => !call.denied);
      if (unanswered.length > 0) {
        throw new AiConfigurationError(
          'The conversation ends with tool calls that wait for approval. Add a `tool-approval-response` for each to ' +
            `\`messages\`: ${unanswered.map((call) => `${call.toolName} (${call.toolCallId})`).join(', ')}.`,
        );
      }
    } else if (open.length > 0) {
      settled.push({
        role: 'tool',
        content: open.map(({ toolCallId, toolName, reason }) => ({
          type: 'tool-result',
          toolCallId,
          toolName,
          output: { type: 'execution-denied', reason: reason ?? UNANSWERED },
        })),
      });
    }
  }
  return settled;
}

type AssistantParts = Exclude<Extract<ModelMessage, { role: 'assistant' }>['content'], string>;

/** The calls that asked for approval, and neither ran nor were approved. The provider settles those it runs itself. */
function openCalls(parts: AssistantParts, answers: ToolContent) {
  const finished = new Set(answers.flatMap((part) => (part.type === 'tool-result' ? [part.toolCallId] : [])));
  return parts.flatMap((request) => {
    if (request.type !== 'tool-approval-request' || finished.has(request.toolCallId)) {
      return [];
    }
    const call = parts.find((part) => part.type === 'tool-call' && part.toolCallId === request.toolCallId);
    const answer = answers.find((part) => part.type === 'tool-approval-response' && part.approvalId === request.approvalId);
    if (call?.type !== 'tool-call' || call.providerExecuted || (answer?.type === 'tool-approval-response' && answer.approved)) {
      return [];
    }
    const reason = answer?.type === 'tool-approval-response' ? answer.reason : undefined;
    return [{ toolCallId: call.toolCallId, toolName: call.toolName, denied: answer !== undefined, reason }];
  });
}
