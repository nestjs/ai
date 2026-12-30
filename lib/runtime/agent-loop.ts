import type { ModelMessage, ToolModelMessage, UIMessageChunk } from 'ai';
import { AiBudgetExceededError, AiError } from '../errors/ai.errors.js';
import type { AiStep, AiTextResult } from '../interfaces/ai-result.interface.js';
import type { AiUsage, AiUsageEvent } from '../interfaces/ai-usage.interface.js';
import { addCost, addUsage, ZERO_USAGE } from '../utils/usage.util.js';
import { runApprovedCalls } from './approvals.js';
import { runStep, type StepAttempt } from './model-policy.js';
import type { CallPlan } from './call-plan.js';
import { answeredOutcome, generateStep, streamStep, wantsAnotherStep, type StepOutcome, type StepOutput } from './steps.js';

export type LoopMode =
  | { stream: false; output?: StepOutput }
  | { stream: true; emit: (chunk: UIMessageChunk) => void };

export interface LoopResult {
  result: AiTextResult;
  /** The last step's parsed answer (structured output). */
  output?: unknown;
  /** The last step's `finish` chunk (streams). */
  finish?: UIMessageChunk;
}

/**
 * The agent loop: a model call, then, while the model asks for tools (which run inside the call), another one with
 * the conversation so far, up to `maxSteps`. Each model call runs under its resilience policies (retry, timeout,
 * fallback); the budget is checked before each. `report` receives a usage event per model call that answered.
 */
export async function runLoop(plan: CallPlan, mode: LoopMode, report: (event: AiUsageEvent) => void): Promise<LoopResult> {
  const messages: ModelMessage[] = [...plan.messages];
  const responseMessages: ModelMessage[] = [];
  const steps: AiStep[] = [];
  let usage: AiUsage = ZERO_USAGE;
  let cost: number | undefined;
  let last: (StepOutcome & { finish?: UIMessageChunk }) | undefined;

  const approved = await runApprovedCalls(plan, mode.stream ? mode.emit : undefined);
  if (approved) {
    // In the message of the answers: `ai` runs an approved call whose result is not in it.
    const answers = messages.pop() as ToolModelMessage;
    messages.push({ ...answers, content: [...answers.content, ...approved.content] });
    responseMessages.push(approved);
  }

  for (let index = 0; index < plan.maxSteps; index++) {
    assertWithinBudget(plan, usage, cost);
    const conversation = [...messages];
    const run = async (attempt: StepAttempt) => {
      let outcome: StepOutcome & { finish?: UIMessageChunk };
      try {
        outcome = mode.stream
          ? await streamStep(plan, index, conversation, attempt, index === 0 && !approved)
          : await generateStep(plan, index, conversation, attempt, mode.output);
      } catch (error) {
        // An answer that is not the object still cost its tokens.
        const answered = answeredOutcome(error);
        if (answered) {
          report(usageEvent(plan, attempt, answered, mode.stream));
        }
        throw error;
      }
      report(usageEvent(plan, attempt, outcome, mode.stream));
      return outcome;
    };
    const { value, attempts } = await runStep(plan, run, mode.stream ? (chunk) => mode.emit(chunk as UIMessageChunk) : undefined);

    assertDistinctApprovals(value);
    last = value;
    steps.push({ ...value.step, attempts });
    usage = addUsage(usage, value.step.usage);
    cost = addCost(cost, value.step.cost);
    messages.push(...value.responseMessages);
    responseMessages.push(...value.responseMessages);
    if (!wantsAnotherStep(value)) {
      break;
    }
  }

  const final = last!;
  return {
    result: {
      text: final.step.text,
      finishReason: final.step.finishReason,
      steps,
      usage,
      ...(cost !== undefined && { cost }),
      toolCalls: steps.flatMap((step) => step.toolCalls),
      toolResults: steps.flatMap((step) => step.toolResults),
      pendingApprovals: final.pendingApprovals,
      responseMessages,
      model: final.step.model,
    },
    ...('output' in final && { output: final.output }),
    ...(final.finish && { finish: final.finish }),
  };
}

/** Throws when a call that waits shares its id with another: the person would approve one, and the other could run. */
function assertDistinctApprovals({ step, pendingApprovals }: StepOutcome): void {
  const shared = pendingApprovals.find(({ toolCallId }) => step.toolCalls.filter((call) => call.toolCallId === toolCallId).length > 1);
  if (shared) {
    throw new AiError(
      `The model's response at step ${step.index} has more than one tool call with the id "${shared.toolCallId}", ` +
        `so nobody can tell which call of "${shared.toolName}" an approval is for.`,
    );
  }
}

/** The usage event of a model call that answered. */
export function usageEvent(plan: CallPlan, attempt: StepAttempt, outcome: StepOutcome, stream: boolean): AiUsageEvent {
  return {
    ...(plan.label !== undefined && { label: plan.label }),
    model: attempt.model.info,
    step: outcome.step.index,
    attempt: attempt.attempt,
    fallback: attempt.fallback,
    stream,
    usage: outcome.step.usage,
    ...(outcome.step.cost !== undefined && { cost: outcome.step.cost }),
    durationMs: Math.round(outcome.durationMs),
    finishReason: outcome.step.finishReason,
  };
}

/** Throws when the call has spent its budget. */
export function assertWithinBudget(plan: Pick<CallPlan, 'budget'>, usage: AiUsage, cost: number | undefined): void {
  const budget = plan.budget;
  if (!budget) {
    return;
  }
  const overTokens = budget.maxTokens !== undefined && usage.totalTokens >= budget.maxTokens;
  const overCost = budget.maxCost !== undefined && (cost ?? 0) >= budget.maxCost;
  if (overTokens || overCost) {
    throw new AiBudgetExceededError(usage, cost, budget);
  }
}
