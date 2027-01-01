import { asSchema, type ModelMessage, type ToolContent, type ToolModelMessage, type UIMessageChunk } from 'ai';
import { AiConfigurationError, AiToolError } from '../errors/ai.errors.js';
import type { AiToolCall, AiToolResult } from '../interfaces/ai-result.interface.js';
import { INTERNAL_ERROR_MESSAGE } from '../utils/errors.util.js';
import { isSameInput } from '../utils/original-input.util.js';
import { toolMessage } from '../utils/tool-message.util.js';
import type { CallPlan } from './call-plan.js';
import { callSignal } from './model-policy.js';

/** What the model is told of a call the person never answered. */
const UNANSWERED = 'The person did not approve the call.';
/**
 * What the model is told of an approved call without a result. `ai` runs only the approved calls of the last message, so
 * it either never ran, or ran in a model call that failed afterwards.
 */
const NO_RESULT = 'The person approved the call, but its result is missing: it may or may not have run.';

/**
 * The conversation with every approval request settled. A request the person passed over, by writing something else, is
 * denied: `ai` rejects a conversation with a tool call that has no result. A conversation that ends with an open
 * request, or with an answer to a call that is no longer open, or that is not one of the `runnable` agent functions,
 * throws before any approved call runs.
 */
export function settleApprovals(messages: readonly ModelMessage[], runnable: readonly string[]): ModelMessage[] {
  const settled: ModelMessage[] = [];
  for (let index = 0; index < messages.length; index++) {
    const message = messages[index]!;
    settled.push(message);
    // The answers and results of a message's calls are in the tool messages right after it: ids may repeat later on.
    const replies: ToolModelMessage[] = [];
    for (let next = messages[index + 1]; next?.role === 'tool'; next = messages[index + 1]) {
      replies.push(next);
      index++;
    }
    const answers = replies.flatMap((reply) => reply.content);
    const parts = message.role === 'assistant' && typeof message.content !== 'string' ? message.content : [];
    const open = openCalls(parts, answers);
    if (index === messages.length - 1) {
      assertAnswered(parts, open, answers, runnable);
      if (answers.some((part) => part.type === 'tool-approval-response')) {
        // In one message: `ai` reads only the last one, and would miss other answers, or that an approved call already ran.
        settled.push({ ...replies.at(-1)!, content: withoutRepeats(answers) });
      } else {
        settled.push(...replies);
      }
      continue;
    }
    settled.push(...replies);
    if (open.length > 0) {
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

/**
 * Runs the approved calls the conversation ends with, before the first model call: `ai` would run them inside it, and
 * an attempt that ran a function can have no timeout, retry or fallback. Resolves with the message of their results, or
 * `undefined` when there are none; the calls the person denied are left to `ai`. A stream gets its chunks from `emit`.
 */
export async function runApprovedCalls(plan: CallPlan, emit: (chunk: UIMessageChunk) => void = () => {}): Promise<ToolModelMessage | undefined> {
  const [request, reply] = plan.messages.slice(-2);
  if (request?.role !== 'assistant' || typeof request.content === 'string' || reply?.role !== 'tool') {
    return undefined;
  }
  const calls = openCalls(request.content, reply.content).filter((call) => call.approved);
  if (calls.length === 0) {
    return undefined;
  }
  const signal = callSignal(plan);
  signal.throwIfAborted();
  emit({ type: 'start' });
  // For the functions' progress.
  plan.running = { commit: () => {}, emit: (chunk) => emit(chunk as UIMessageChunk) };
  const results = await Promise.all(
    calls.map(async ({ toolCallId, toolName, input, schemaInput }) => {
      const result = await runApprovedCall(plan, { toolCallId, toolName, input }, schemaInput, signal);
      emit(
        result.error === undefined
          ? { type: 'tool-output-available', toolCallId, output: result.output }
          : { type: 'tool-output-error', toolCallId, errorText: result.error },
      );
      return result;
    }),
  ).finally(() => (plan.running = undefined));
  signal.throwIfAborted();
  return toolMessage(results);
}

async function runApprovedCall(plan: CallPlan, call: AiToolCall, schemaInput: unknown, abortSignal: AbortSignal): Promise<AiToolResult> {
  const tool = plan.tools![call.toolName]!;
  try {
    // As `ai` does: the history may have changed since. It may also have been stored as JSON, where a `Date` is a string:
    // the function gets `checked.value` when that is what the person saw. It may not be when `ai` is too old to keep the
    // original input, which would be transformed twice.
    const checked = await asSchema(tool.inputSchema).validate?.(schemaInput);
    if (checked && !checked.success) {
      throw new AiToolError(`Invalid input: ${checked.error.message}`, call.toolName);
    }
    const restored = checked !== undefined && isSameInput(checked.value, call.input);
    if (checked && !restored && schemaInput !== call.input) {
      throw new AiToolError('Invalid input: it is not the one the person approved', call.toolName);
    }
    const output: unknown = await tool.execute!(restored ? checked.value : call.input, { toolCallId: call.toolCallId, messages: plan.messages, abortSignal } as never);
    return { ...call, output };
  } catch (error) {
    return { ...call, error: error instanceof AiToolError ? error.message : INTERNAL_ERROR_MESSAGE };
  }
}

/** The first answer to each request counts: `ai` 7.0 would act on every one, and run an approved call again. */
function withoutRepeats(answers: ToolContent): ToolContent {
  const seen = new Set<string>();
  return answers.filter((part) => {
    if (part.type !== 'tool-approval-response') {
      return true;
    }
    const repeated = seen.has(part.approvalId);
    seen.add(part.approvalId);
    return !repeated;
  });
}

/** Throws unless the answers a conversation ends with are those its last calls wait for, and the approved ones can run. */
function assertAnswered(
  parts: AssistantParts,
  open: ReturnType<typeof openCalls>,
  answers: ToolContent,
  runnable: readonly string[],
): void {
  const unanswered = open.filter((call) => !call.answered);
  if (unanswered.length > 0) {
    throw new AiConfigurationError(
      'The conversation ends with tool calls that wait for approval. Add a `tool-approval-response` for each to ' +
        `\`messages\`: ${unanswered.map((call) => `${call.toolName} (${call.toolCallId})`).join(', ')}.`,
    );
  }
  const missing = open.filter((call) => call.approved && !runnable.includes(call.toolName));
  if (missing.length > 0) {
    throw new AiConfigurationError(
      `The conversation ends with approved calls that can't run here: ${missing.map((call) => `${call.toolName} (${call.toolCallId})`).join(', ')}. ` +
        'List the agent functions in `tools`, and resume with `generateText()` or `streamText()`, not in a durable run.',
    );
  }
  const requested = new Set(parts.flatMap((part) => (part.type === 'tool-approval-request' ? [part.approvalId] : [])));
  const late = answers.flatMap((part) =>
    part.type === 'tool-approval-response' && !requested.has(part.approvalId) ? [part.approvalId] : [],
  );
  if (late.length > 0) {
    // `ai` would run an approved call again, or one the model was told was denied.
    throw new AiConfigurationError(
      `The conversation ends with answers to approval requests that are not open: ${late.join(', ')}. ` +
        'Send an answer right after the message that asks for it, and only once.',
    );
  }
}

type AssistantParts = Exclude<Extract<ModelMessage, { role: 'assistant' }>['content'], string>;

/** The calls that asked for approval and have no result. The provider settles those it runs itself. */
function openCalls(parts: AssistantParts, answers: ToolContent) {
  const finished = new Set(answers.flatMap((part) => (part.type === 'tool-result' ? [part.toolCallId] : [])));
  return parts.flatMap((request) => {
    if (request.type !== 'tool-approval-request' || finished.has(request.toolCallId)) {
      return [];
    }
    const call = parts.find((part) => part.type === 'tool-call' && part.toolCallId === request.toolCallId);
    const answer = answers.find((part) => part.type === 'tool-approval-response' && part.approvalId === request.approvalId);
    if (call?.type !== 'tool-call' || call.providerExecuted) {
      return [];
    }
    const { approved = false, reason } = answer?.type === 'tool-approval-response' ? answer : {};
    return [
      {
        toolCallId: call.toolCallId,
        toolName: call.toolName,
        input: call.input,
        /** What the schema got, before it transformed it. `ai` keeps it when it is not the same. */
        schemaInput: 'inputSchemaInput' in request ? request.inputSchemaInput : call.input,
        answered: answer !== undefined,
        approved,
        reason: approved ? NO_RESULT : reason,
      },
    ];
  });
}
