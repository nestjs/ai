import { generateText, NoObjectGeneratedError, Output, streamText, type FinishReason, type GenerateTextEndEvent, type ModelMessage, type Schema, type UIMessageChunk } from 'ai';
import { AiOutputError, AiToolError } from '../errors/ai.errors.js';
import type { AiPendingToolCall, AiStep, AiToolCall, AiToolResult } from '../interfaces/ai-result.interface.js';
import type { ResolvedModel } from '../models/ai-models.service.js';
import { costOf, toUsage } from '../utils/usage.util.js';
import type { StepAttempt } from './model-policy.js';
import type { CallPlan } from './call-plan.js';

/** One model call's outcome, as the loop reads it. */
export interface StepOutcome {
  step: Omit<AiStep, 'attempts'>;
  /** The tool calls that wait for a person's approval. */
  pendingApprovals: AiPendingToolCall[];
  /** The assistant (and tool) messages the step added to the conversation. */
  responseMessages: ModelMessage[];
  /** The parsed answer, for structured output on a final step. */
  output?: unknown;
  durationMs: number;
}

/** Structured output: the `ai` schema of the answer, with its name and description. */
export interface StepOutput {
  schema: Schema<unknown>;
  name?: string;
  description?: string;
}

/** Whether the loop goes on after a step: the model asked for tools, they ran, and none waits for approval. */
export function wantsAnotherStep(outcome: StepOutcome): boolean {
  return outcome.step.finishReason === 'tool-calls' && outcome.step.toolResults.length > 0 && outcome.pendingApprovals.length === 0;
}

function callSettings(plan: CallPlan, model: ResolvedModel, messages: ModelMessage[], attempt: StepAttempt, output?: StepOutput) {
  return {
    model: model.model,
    ...(plan.instructions !== undefined && { instructions: plan.instructions }),
    messages,
    ...(plan.tools && { tools: plan.tools }),
    ...(plan.toolApproval && { toolApproval: plan.toolApproval }),
    ...(plan.toolChoice !== undefined && { toolChoice: plan.toolChoice }),
    ...(output && {
      output: Output.object({
        schema: output.schema,
        ...(output.name !== undefined && { name: output.name }),
        ...(output.description !== undefined && { description: output.description }),
      }),
    }),
    ...plan.settingsFor(model),
    // Retries are the call's resilience policies'.
    maxRetries: 0,
    abortSignal: attempt.signal,
  };
}

/** One model call with `generateText()`: its tool calls run inside it. */
export async function generateStep(
  plan: CallPlan,
  index: number,
  messages: ModelMessage[],
  attempt: StepAttempt,
  output?: StepOutput,
): Promise<StepOutcome> {
  const started = performance.now();
  // A tool that starts commits the attempt (`onExecute`): another attempt would run it again.
  plan.running = attempt;
  let result: Awaited<ReturnType<typeof generateText>>;
  let ended: GenerateTextEndEvent | undefined;
  try {
    result = await generateText({
      ...callSettings(plan, attempt.model, messages, attempt, output),
      // Not `onStepEnd`: a step's messages leave out what the model is told of the calls a person denied.
      onEnd: (event: GenerateTextEndEvent) => {
        ended = event;
      },
    } as Parameters<typeof generateText>[0]);
  } catch (error) {
    // `ai` reads the object of any answer that ends with `stop`, one that calls tools too.
    if (output && ended && NoObjectGeneratedError.isInstance(error)) {
      const outcome: StepOutcome = {
        step: describeStep(index, attempt.model, ended),
        pendingApprovals: pendingApprovalsOf(ended.content),
        responseMessages: [...ended.responseMessages] as ModelMessage[],
        durationMs: performance.now() - started,
      };
      if (wantsAnotherStep(outcome) || outcome.pendingApprovals.length > 0) {
        return outcome;
      }
    }
    // The model answered, and its answer is not the object: no retry or other model is tried.
    if (output && NoObjectGeneratedError.isInstance(error)) {
      const text = error.text ?? '';
      throw answeredWith(toOutputError(error, text), {
        step: describeStep(index, attempt.model, { text, content: [], finishReason: error.finishReason ?? 'other', usage: error.usage }),
        pendingApprovals: [],
        responseMessages: [],
        durationMs: performance.now() - started,
      });
    }
    throw error;
  } finally {
    release(plan, attempt);
  }
  const outcome: StepOutcome = {
    step: describeStep(index, attempt.model, {
      text: result.text,
      content: result.content,
      finishReason: result.finishReason,
      usage: result.usage,
    }),
    pendingApprovals: pendingApprovalsOf(result.content),
    responseMessages: [...result.responseMessages] as ModelMessage[],
    durationMs: performance.now() - started,
  };
  if (output && !wantsAnotherStep(outcome) && outcome.pendingApprovals.length === 0) {
    try {
      outcome.output = result.output;
    } catch (error) {
      throw answeredWith(toOutputError(error, result.text), outcome);
    }
  }
  return outcome;
}

/** The model calls that answered, and whose answer is not the object: their tokens were spent all the same. */
const answered = new WeakMap<AiOutputError, StepOutcome>();

function answeredWith(error: AiOutputError, outcome: StepOutcome): AiOutputError {
  answered.set(error, outcome);
  return error;
}

/** The outcome of the model call that answered with what `error` (an `AiOutputError`) rejects. */
export function answeredOutcome(error: unknown): StepOutcome | undefined {
  return error instanceof AiOutputError ? answered.get(error) : undefined;
}

/** An answer that is not JSON, or does not match the schema. */
function toOutputError(error: unknown, text: string): AiOutputError {
  const cause = (error as { cause?: unknown })?.cause ?? error;
  return new AiOutputError(
    `The model's answer does not match the schema: ${(cause as Error)?.message ?? String(cause)}`,
    text,
    { cause: error },
  );
}

/**
 * One model call with `streamText()`, its UI message chunks sent with `attempt.emit()` as they come. Until the first
 * chunk with content arrives the attempt can still fail and be retried: the chunks before it (`OPENING_CHUNKS`) are
 * held. The first one sent commits the attempt, and a failure after it is final. The step's `finish` chunk is
 * held for the loop, which writes one when the last step ends.
 */
export async function streamStep(
  plan: CallPlan,
  index: number,
  messages: ModelMessage[],
  attempt: StepAttempt,
  sendStart: boolean,
): Promise<StepOutcome & { finish?: UIMessageChunk }> {
  const emit = (chunk: UIMessageChunk) => attempt.emit(chunk);
  plan.running = attempt;
  try {
    return await streamAttempt(plan, index, messages, attempt, emit, sendStart);
  } finally {
    release(plan, attempt);
  }
}

/**
 * Ends `attempt`'s hold on the step's tools. An attempt that timed out settles after the next one (a retry, a fallback)
 * has started: that one's tools must still commit it.
 */
function release(plan: CallPlan, attempt: StepAttempt): void {
  if (plan.running === attempt) {
    plan.running = undefined;
  }
}

/**
 * The chunks that open a stream and carry no content yet: Anthropic's `message_start` comes as a `custom` one. Not
 * `reasoning-start`: the model is at work then, and may send nothing until it has finished thinking.
 * `ai` sends `tool-output-denied`, for a call the person denied, before it calls the model.
 */
const OPENING_CHUNKS = new Set<UIMessageChunk['type']>(['start', 'start-step', 'custom', 'text-start', 'tool-output-denied']);

async function streamAttempt(
  plan: CallPlan,
  index: number,
  messages: ModelMessage[],
  attempt: StepAttempt,
  emit: (chunk: UIMessageChunk) => void,
  sendStart: boolean,
): Promise<StepOutcome & { finish?: UIMessageChunk }> {
  const started = performance.now();
  let failure: unknown;
  const chunkMs = plan.chunkTimeouts.get(attempt.model);
  const result = streamText({
    ...callSettings(plan, attempt.model, messages, attempt),
    ...(chunkMs !== undefined && { timeout: { chunkMs } }),
    // Errors are read from the chunks; `ai` would log them to the console.
    onError: () => {},
  } as Parameters<typeof streamText>[0]);
  const chunks = result.toUIMessageStream({
    sendStart,
    sendFinish: true,
    onError: (error: unknown) => {
      // A tool's error is what the model was told; anything else is the stream's failure.
      if (error instanceof AiToolError) {
        return error.message;
      }
      failure = error;
      return 'An error occurred.';
    },
  });

  const held: UIMessageChunk[] = [];
  let opened = false;
  let finish: UIMessageChunk | undefined;
  const reader = (chunks as ReadableStream<UIMessageChunk>).getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value.type === 'error') {
        // `failure` was set by `onError` for this chunk.
        throw failure ?? new Error(value.errorText);
      }
      if (value.type === 'abort') {
        attempt.signal.throwIfAborted();
        continue;
      }
      if (value.type === 'finish') {
        finish = value;
        continue;
      }
      if (!opened && OPENING_CHUNKS.has(value.type)) {
        held.push(value);
        continue;
      }
      if (!opened) {
        opened = true;
        held.splice(0).forEach(emit);
      }
      emit(value);
    }
  } finally {
    reader.releaseLock();
  }
  attempt.signal.throwIfAborted();
  if (!opened) {
    // An empty answer (no content at all): what it held still opens the message.
    held.splice(0).forEach(emit);
  }

  const [text, content, finishReason, usage, responseMessages] = await Promise.all([
    result.text,
    result.content,
    result.finishReason,
    result.usage,
    result.responseMessages,
  ]);
  return {
    step: describeStep(index, attempt.model, { text, content, finishReason, usage }),
    pendingApprovals: pendingApprovalsOf(content),
    responseMessages: [...responseMessages] as ModelMessage[],
    durationMs: performance.now() - started,
    ...(finish && { finish }),
  };
}

function pendingApprovalsOf(content: ReadonlyArray<{ type: string }>): AiPendingToolCall[] {
  return (content as ReadonlyArray<{ type: string; approvalId: string; reason?: string; toolCall: AiToolCall }>)
    .filter((part) => part.type === 'tool-approval-request')
    .map(({ approvalId, reason, toolCall: { toolCallId, toolName, input } }) => ({
      approvalId,
      toolCallId,
      toolName,
      input,
      ...(reason !== undefined && { reason }),
    }));
}

type ContentPart = { type: string; toolCallId?: string; toolName?: string; input?: unknown; output?: unknown; error?: unknown; providerExecuted?: boolean };

function describeStep(
  index: number,
  model: ResolvedModel,
  result: { text: string; content: ReadonlyArray<unknown>; finishReason: FinishReason; usage: Parameters<typeof toUsage>[0] },
): Omit<AiStep, 'attempts'> {
  const toolCalls: AiToolCall[] = [];
  const toolResults: AiToolResult[] = [];
  let finishReason = result.finishReason;
  for (const part of result.content as ContentPart[]) {
    const call = { toolCallId: part.toolCallId ?? '', toolName: part.toolName ?? '', input: part.input };
    if (part.type === 'tool-call') {
      toolCalls.push(call);
      // Some OpenAI-compatible servers end an answer that calls tools with `stop`. `ai` runs those tools all the same.
      if (finishReason === 'stop' && !part.providerExecuted) {
        finishReason = 'tool-calls';
      }
    } else if (part.type === 'tool-result') {
      toolResults.push({ ...call, output: part.output });
    } else if (part.type === 'tool-error') {
      toolResults.push({ ...call, error: String(part.error) });
    }
  }
  const usage = toUsage(result.usage);
  const cost = costOf(usage, model.pricing);
  return {
    index,
    model: model.info,
    text: result.text,
    toolCalls,
    toolResults,
    finishReason,
    usage,
    ...(cost !== undefined && { cost }),
  };
}
